from core import judge, parse_json
"""Self-check without a GPU: python test_local.py"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import cord
import evaluate
import gst
from core import judge

assert gst.gstin_checksum("27AAPFU0939F1Z") == "V"  # public sample GSTIN 27AAPFU0939F1ZV

# CORD: a real test-split label passes; a tampered one fails
gt = {"menu": {"nm": "JASMINE MT ( L )", "cnt": "1", "price": "24,000", "sub": {"nm": "COCONUT JELLY ( L )", "price": "4,000"}},
      "sub_total": {"subtotal_price": "28,000"},
      "total": {"total_price": "28,000", "cashprice": "100,000", "changeprice": "72,000"}}
lab = cord.normalize(cord.label_from_gt(gt))
assert lab["total"] == 28000 and cord.check(lab) == [], cord.check(lab)
assert cord.check({**lab, "change": 70000})

with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable, "gen_invoices.py", "--n", "60", "--out", tmp, "--seed", "7"],
                   check=True, cwd=Path(__file__).parent)
    labels = evaluate.load_labels(tmp)

    # every generated invoice passes every check; a tampered one fails
    for l in labels:
        assert gst.check(gst.normalize(l)) == [], (l["file"], gst.check(gst.normalize(l)))
    assert gst.check({**gst.normalize(labels[0]), "total": labels[0]["total"] + 10})

    # fake "model": right most of the time, with typical mistakes
    rng = random.Random(0)

    def fake(l):
        d = {k: l[k] for k in gst.FIELDS + ["line_items"]}
        if rng.random() < 0.2:
            d["total"] = round(d["total"] + rng.choice([1, 9, 90]), 2)
        if rng.random() < 0.1:
            d["invoice_number"] = d["invoice_number"].replace("0", "8", 1)
        if d["buyer_gstin"] is None and rng.random() < 0.5:
            d["buyer_gstin"] = d["seller_gstin"]  # hallucinated buyer GSTIN
        if rng.random() < 0.05:
            d["invoice_date"] = None  # model abstains
        return json.dumps(d)

    raws = []
    for l in labels:
        ra, rb = fake(l), fake(l)
        # crop reads happen only when A and B disagree; zoomed in, the fake model is right 80% of the time
        crops = None if ra == rb else [json.dumps({k: l[k] for k in gst.FIELDS}) if rng.random() < 0.8 else fake(l)] * 2
        raws.append({"file": l["file"], "raw_a": ra, "raw_b": rb, "raw_crops": crops})
    rep = evaluate.score(gst, labels, raws)
    evaluate.print_report(rep)
    v = rep["variants"]["all"]
    assert v[evaluate.OURS]["accuracy_among_accepted"] > v["Patram alone (baseline)"]["accuracy_among_accepted"]
    assert v[evaluate.OURS]["accepted"] > v["+ checks + second read"]["accepted"]  # tiebreak recovers answers
    assert {a["status"] for a in rep["answers"]} >= {"accept", "review"}

    # both reads say "not printed" -> abstain; reads disagree, crop sides with one -> majority value
    b2c = next(l for l in labels if l["buyer_gstin"] is None)
    raw = json.dumps({k: b2c[k] for k in gst.FIELDS + ["line_items"]})
    assert judge(gst, raw, raw)["buyer_gstin"]["status"] == "abstain"
    wrong = json.dumps({**json.loads(raw), "invoice_number": "X/1"})
    assert judge(gst, raw, wrong)["invoice_number"]["status"] == "review"
    r = judge(gst, wrong, raw, [raw, raw])["invoice_number"]
    assert r["status"] == "accept" and r["value"] == b2c["invoice_number"].replace(" ", ""), r

# broken JSON never gets accepted
assert all(r["status"] != "accept" for r in judge(gst, "sorry", "sorry").values())

print("\nall checks passed")

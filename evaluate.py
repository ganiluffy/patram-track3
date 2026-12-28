"""One script for the whole evaluation: run Patram 1.5 on a labelled folder, then score every variant.

  python evaluate.py --type gst  --data data/test --out results/gst      # runs model (resumes), scores
  python evaluate.py --type cord --data data/cord --out results/cord
  python evaluate.py --type gst  --data data/test --out results/gst --score-only   # no GPU

Use a separate --out per dataset: raw model outputs are cached by file name in <out>/raw.jsonl.
A labelled folder = images + labels.jsonl (one JSON per line: "file", optional "tags", and the fields).
"""
import argparse
import csv
import json
import time
from pathlib import Path

from core import SCHEMAS, judge, same

VARIANTS = {  # name: judge() options
    "Patram alone (baseline)": dict(use_checks=False, use_agree=False, use_crop=False),
    "+ field checks": dict(use_checks=True, use_agree=False, use_crop=False),
    "+ second read": dict(use_checks=False, use_agree=True, use_crop=False),
    "+ checks + second read": dict(use_checks=True, use_agree=True, use_crop=False),
    "+ crop re-read tiebreak (ours)": dict(use_checks=True, use_agree=True, use_crop=True),
    "ours, whole-document review": dict(use_checks=True, use_agree=True, use_crop=True, whole_doc=True),
}
OURS = "+ crop re-read tiebreak (ours)"


def load_labels(data):
    with open(Path(data) / "labels.jsonl", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def collect(ask, schema, data, labels, cache):
    from pipeline import open_image, read_document
    done = set()
    if cache.exists():
        with open(cache, encoding="utf-8") as fh:
            done = {json.loads(line)["file"] for line in fh if line.strip()}
    with open(cache, "a", encoding="utf-8") as fh:
        for n, lab in enumerate(labels, 1):
            if lab["file"] in done:
                continue
            t = time.time()
            raw_a, raw_b, raw_crops = read_document(ask, schema, open_image(Path(data) / lab["file"]))
            rec = {"file": lab["file"], "raw_a": raw_a, "raw_b": raw_b, "raw_crops": raw_crops,
                   "seconds": round(time.time() - t, 1)}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{n}/{len(labels)}] {lab['file']}  {rec['seconds']}s", flush=True)


def metrics(schema, rows, opts):
    n = acc = right = review = abst = abst_right = docs_auto = 0
    for _, raw, truth in rows:
        auto = True
        for f, r in judge(schema, raw["raw_a"], raw["raw_b"], raw.get("raw_crops"), **opts).items():
            n += 1
            if r["status"] == "accept":
                acc += 1
                right += same(r["value"], truth[f])
            elif r["status"] == "review":
                review += 1
                auto = False
            else:
                abst += 1
                abst_right += truth[f] is None
        docs_auto += auto
    return {"accepted": acc / n, "accuracy_among_accepted": right / acc if acc else 1.0,
            "sent_to_review": review / n, "abstained": abst / n,
            "abstain_correct": abst_right / abst if abst else 1.0,
            "wrong_accepted": acc - right, "answers": n, "docs_fully_automatic": docs_auto / len(rows)}


def score(schema, labels, raws):
    by_file = {r["file"]: r for r in raws}
    rows = [(lab, by_file[lab["file"]], schema.normalize(lab)) for lab in labels if lab["file"] in by_file]
    tags = sorted({t for lab, _, _ in rows for t in lab.get("tags", [])})
    subsets = {"all": rows, **{t: [r for r in rows if t in r[0].get("tags", [])] for t in tags}}
    rep = {"documents": {k: len(v) for k, v in subsets.items()}, "field_accuracy_patram_alone": {}, "variants": {}}
    alone = [(judge(schema, raw["raw_a"], raw["raw_b"], **VARIANTS["Patram alone (baseline)"]), truth)
             for _, raw, truth in rows]
    for f in schema.FIELDS:
        rep["field_accuracy_patram_alone"][f] = sum(same(j[f]["value"], t[f]) for j, t in alone) / len(rows)
    for name, sub in subsets.items():
        rep["variants"][name] = {vn: metrics(schema, sub, opts) for vn, opts in VARIANTS.items()}
    secs = [r[1]["seconds"] for r in rows if r[1].get("seconds")]
    rep["avg_seconds_per_doc"] = sum(secs) / len(secs) if secs else None
    rep["avg_reads_per_doc"] = sum(2 + len(r[1].get("raw_crops") or []) for r in rows) / len(rows)
    rep["answers"] = []  # every answer of our pipeline with its status, for failure analysis
    for lab, raw, truth in rows:
        for f, r in judge(schema, raw["raw_a"], raw["raw_b"], raw.get("raw_crops"), **VARIANTS[OURS]).items():
            rep["answers"].append({"file": lab["file"], "tags": " ".join(lab.get("tags", [])), "field": f,
                                   "value": r["value"], "truth": truth[f], "status": r["status"],
                                   "correct": same(r["value"], truth[f]), "reasons": "; ".join(r["reasons"])})
    return rep


def print_report(rep):
    print("\nDocuments: " + ", ".join(f"{k} {v}" for k, v in rep["documents"].items()))
    if rep["avg_seconds_per_doc"]:
        print(f"Avg time per document: {rep['avg_seconds_per_doc']:.1f}s")
    print(f"Avg Patram reads per document: {rep['avg_reads_per_doc']:.2f} (2 + crops when reads disagree)")
    print("\nField accuracy, Patram alone:")
    for k, v in rep["field_accuracy_patram_alone"].items():
        print(f"  {k:16s} {v:6.1%}")
    for subset, variants in rep["variants"].items():
        print(f"\n[{subset}]{'':24s} accepted  acc|accepted  to review  abstain  wrong accepted  docs auto")
        for name, m in variants.items():
            print(f"  {name:30s} {m['accepted']:7.1%} {m['accuracy_among_accepted']:11.1%} "
                  f"{m['sent_to_review']:10.1%} {m['abstained']:8.1%} {m['wrong_accepted']:9d}/{m['answers']:<5d}"
                  f" {m['docs_fully_automatic']:8.1%}")
    bad = [a for a in rep["answers"] if a["status"] == "accept" and not a["correct"]]
    print(f"\nWrong answers still accepted by ours: {len(bad)}")
    for a in bad[:15]:
        print(f"  {a['file']} [{a['tags']}] {a['field']}: got {a['value']!r}, truth {a['truth']!r}")


def plot(rep, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, m in rep["variants"]["all"].items():
        x, y = m["sent_to_review"] * 100, m["accuracy_among_accepted"] * 100
        ax.scatter(x, y, s=70, marker="*" if "(ours)" in name else "o",
                   label=f"{name}: {m['accepted'] * 100:.1f}% accepted, {m['wrong_accepted']} wrong")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_xlabel("Answers sent to a person (%)")
    ax.set_ylabel("Accuracy among accepted answers (%)")
    ax.set_title("Trade-off: human review vs trust")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", default="gst", choices=SCHEMAS)
    ap.add_argument("--data", default="data/test")
    ap.add_argument("--out", default="results/gst")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    schema = SCHEMAS[a.type]
    labels = load_labels(a.data)[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "raw.jsonl"
    if not a.score_only:
        from pipeline import load_patram
        collect(load_patram(), schema, a.data, labels, cache)
    with open(cache, encoding="utf-8") as fh:
        raws = [json.loads(line) for line in fh if line.strip()]
    rep = score(schema, labels, raws)
    print_report(rep)
    (out / "report.json").write_text(json.dumps({k: v for k, v in rep.items() if k != "answers"}, indent=2),
                                     encoding="utf-8")
    with open(out / "answers.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(rep["answers"][0]))
        w.writeheader()
        w.writerows(rep["answers"])
    plot(rep, out / "tradeoff.png")
    print(f"\nSaved report.json, answers.csv, tradeoff.png in {out}")


if __name__ == "__main__":
    main()

"""TrustLayer live prototype: upload any GST invoice or shop receipt (PDF, scan or phone photo). Every field comes
back as ACCEPT / REVIEW / ABSTAIN with the reason, and a person can correct the REVIEW fields and export the result.

Needs PATRAM_API_KEY (BharatGen's hosted Patram 1.5), or HF_TOKEN and a GPU. Runs locally (`python app.py`,
then open http://localhost:7860) or on a free host such as Render (see render.yaml).
"""
import csv
import html
import json
import os
import tempfile
import time
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

from core import SCHEMAS, judge, merge_crops, parse_json, same
from pipeline import load_patram, read_document

try:
    ask = load_patram()
except ImportError:
    raise SystemExit("PATRAM_API_KEY is not set. Add it as an environment variable (on Render: Environment tab).")

TYPES = {"GST invoice (India)": "gst", "Shop receipt": "cord"}
LABELS = {"seller_gstin": "Seller GSTIN", "buyer_gstin": "Buyer GSTIN", "invoice_number": "Invoice number",
          "invoice_date": "Invoice date", "taxable_value": "Taxable value", "cgst": "CGST", "sgst": "SGST",
          "igst": "IGST", "total": "Total", "subtotal": "Subtotal", "tax": "Tax", "cash": "Cash paid",
          "change": "Change"}
MEANING = {"accept": "Trusted: used automatically", "review": "Send to a person", "abstain": "Not on the page"}
FILTERS = ["All fields", "Needs a person", "Trusted"]
DISAGREE = "reads disagree, no majority"
EMPTY = """<div class="tl-welcome">
  <div class="tl-how3">
    <div><b>1</b><span>Upload a PDF, scan or phone photo<br><i>or click a sample on the left</i></span></div>
    <div><b>2</b><span>Choose GST invoice or shop receipt</span></div>
    <div><b>3</b><span>Press <u>Check this document</u><br><i>about 10&ndash;25 seconds</i></span></div>
  </div>
  <p><b>You get:</b> every field with <span class="tl-badge tl-accept">&#10003; ACCEPT</span>
  <span class="tl-badge tl-review">! REVIEW</span> or <span class="tl-badge tl-abstain">&#8709; ABSTAIN</span> and the reason,
  what each check found, a side-by-side view of Patram's reads, and a review panel where a person fixes the unsure
  fields and exports the approved result.</p>
</div>"""
ICON = {"accept": "&#10003;", "review": "!", "abstain": "&#8709;"}
MAX_BATCH = 10
DOC_AUTO = '<span class="tl-badge tl-accept">&#10003; AUTOMATIC</span>'
DOC_NEEDS = '<span class="tl-badge tl-review">! NEEDS A PERSON</span>'


def fmt(v):
    return "&mdash;" if v is None else html.escape(str(v))


def badge(status):
    return f'<span class="tl-badge tl-{status}">{ICON[status]} {status.upper()}</span>'


def load_page(path, page):
    """Return (RGB image, page count). PDFs are rendered at 200 dpi; photos are turned upright using EXIF."""
    if path.lower().endswith(".pdf"):
        import fitz  # PyMuPDF
        doc = fitz.open(path)
        p = doc[min(max(int(page or 1), 1), doc.page_count) - 1]
        pix = p.get_pixmap(dpi=200)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples), doc.page_count
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB"), 1


def fields_table(state, which):
    if not state:
        return ""
    keep = {"All fields": {"accept", "review", "abstain"}, "Needs a person": {"review"}, "Trusted": {"accept"}}[which]
    rows = [(f, r) for f, r in state["fields"].items() if r["status"] in keep]
    if not rows:
        return '<div class="tl-empty">No fields in this view.</div>'
    body = "".join(
        f'<tr class="tl-row-{r["status"]}"><td class="tl-field">{LABELS.get(f, f)}</td>'
        f'<td class="tl-mono">{fmt(r["value"])}</td><td>{badge(r["status"])}</td>'
        f'<td class="tl-why">{html.escape("; ".join(r["reasons"])) or MEANING[r["status"]]}</td></tr>'
        for f, r in rows)
    return ('<table class="tl-table"><thead><tr><th>Field</th><th>Value</th><th>Status</th><th>Why</th></tr></thead>'
            f"<tbody>{body}</tbody></table>")


def analyse(path, kind_label, page, which, progress=gr.Progress()):
    if not path:
        raise gr.Error("Upload an invoice or receipt first (PDF, PNG, JPG or WEBP), or pick a sample below.")
    try:
        img, pages = load_page(path, page)
    except Exception:
        raise gr.Error("Could not open that file. Please upload a PDF, PNG, JPG or WEBP.")
    schema = SCHEMAS[TYPES[kind_label]]
    steps = ["Patram read 1 of 2 (prompt A)", "Patram read 2 of 2 (prompt B)",
             "Reads disagree: zoomed re-read of the top half", "Zoomed re-read of the bottom half"]
    calls = [0]

    def tracked_ask(image, prompt, **kw):
        progress(calls[0] / 4.5, desc=steps[min(calls[0], 3)])
        calls[0] += 1
        return ask(image, prompt, **kw)

    t = time.time()
    try:
        raw_a, raw_b, crops = read_document(tracked_ask, schema, img)
    except Exception as e:
        raise gr.Error(f"Patram could not be reached ({type(e).__name__}). Please try again in a minute.")
    progress(0.95, desc="Checking GST rules and deciding each field")
    result = judge(schema, raw_a, raw_b, crops)
    secs, reads = time.time() - t, 2 + len(crops or [])

    # what each read said, for the comparison view and the step tracker
    a, b = schema.normalize(parse_json(raw_a)), schema.normalize(parse_json(raw_b))
    c = schema.normalize(merge_crops(crops)) if crops else None
    differ = [f for f in schema.FIELDS if not same(a[f], b[f])]
    unsettled = [f for f in schema.FIELDS if DISAGREE in result[f]["reasons"]]
    rule_issues = sorted({m for r in result.values() for m in r["reasons"] if m != DISAGREE})
    n = {s: sum(r["status"] == s for r in result.values()) for s in ("accept", "review", "abstain")}
    total = len(result)
    unreadable = all("no valid JSON" in r["reasons"] for r in result.values())

    if unreadable:
        head, tone = f"Patram could not read this as a {kind_label}. Every field goes to a person.", "bad"
    elif n["review"] == 0:
        head, tone = "Fully automatic: no field needs a person.", "good"
    else:
        head, tone = (f"{n['review']} of {total} fields sent to a person; "
                      "the rest can be used automatically."), "warn"
    page_note = f" &middot; page {min(max(int(page or 1), 1), pages)} of {pages}" if pages > 1 else ""
    bar = "".join(f'<span class="tl-b-{s}" style="width:{100 * n[s] / total:.1f}%" title="{n[s]} {s}"></span>'
                  for s in ("accept", "review", "abstain") if n[s])
    verdict = (f'<div class="tl-verdict tl-{tone}">{head}</div><div class="tl-bar">{bar}</div><div class="tl-cards">'
               + "".join(f'<div class="tl-card tl-c-{s}"><b>{n[s]}</b><span>{s.upper()}</span><i>{MEANING[s]}</i></div>'
                         for s in ("accept", "review", "abstain"))
               + f'<div class="tl-card tl-c-auto"><b>{round(100 * n["accept"] / total)}%</b><span>AUTOMATED</span>'
               f'<i>{reads} Patram reads &middot; {secs:.1f} s{page_note}</i></div></div>')

    def step(ok, title, note):
        return f'<div class="tl-step tl-s-{ok}"><span>{title}</span><i>{note}</i></div>'
    tracker = '<div class="tl-steps">' + "".join([
        step("done", "1 &middot; Read with prompt A", "full page"),
        step("done", "2 &middot; Read with prompt B", f"agree on {total - len(differ)} of {total} fields"),
        step("done" if crops else "skip", "3 &middot; Zoomed re-read",
             f"settled {len(differ) - len(unsettled)} of {len(differ)} disagreements" if crops else "not needed: reads agree"),
        step("warn" if rule_issues else "done", "4 &middot; GST rule checks",
             f"{len(rule_issues)} issue{'s' * (len(rule_issues) != 1)} found" if rule_issues else "all passed"),
        step("done", "5 &middot; Decision", f"{n['accept']} accept &middot; {n['review']} review &middot; {n['abstain']} abstain"),
    ]) + "</div>"

    cmp_rows = "".join(
        f'<tr><td class="tl-field">{LABELS.get(f, f)}</td>'
        f'<td class="tl-mono{" tl-diff" if f in differ else ""}">{fmt(a[f])}</td>'
        f'<td class="tl-mono{" tl-diff" if f in differ else ""}">{fmt(b[f])}</td>'
        f'<td class="tl-mono">{fmt(c[f]) if c else "&middot;"}</td>'
        f'<td class="tl-mono"><b>{fmt(result[f]["value"])}</b></td><td>{badge(result[f]["status"])}</td></tr>'
        for f in schema.FIELDS)
    compare = ('<div class="tl-scroll"><table class="tl-table tl-cmp"><thead><tr><th>Field</th><th>Read A</th><th>Read B</th><th>Zoomed crops</th>'
               f'<th>Final</th><th>Status</th></tr></thead><tbody>{cmp_rows}</tbody></table></div>'
               '<div class="tl-note">Highlighted cells: the two reads disagree. A zoomed re-read can settle them by '
               '2-of-3 majority.</div>')

    review_rows = [[LABELS.get(f, f), "" if r["value"] is None else str(r["value"]),
                    "" if r["value"] is None else str(r["value"])]
                   for f, r in result.items() if r["status"] == "review"]
    reasons = "\n".join(f"- **{LABELS.get(f, f)}**: {'; '.join(r['reasons'])}"
                         for f, r in result.items() if r["status"] == "review")
    state = {"file": Path(path).name, "document_type": TYPES[kind_label], "page": int(page or 1),
             "patram_reads": reads, "seconds": round(secs, 1), "fields": result,
             "raw_reads": {"prompt_a": raw_a, "prompt_b": raw_b, "zoomed_crops": crops}}
    out = Path(tempfile.mkdtemp()) / (Path(path).stem + "_trustlayer.json")
    out.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    review_msg = (f"**{len(review_rows)} field{'s' * (len(review_rows) != 1)} need{'s' * (len(review_rows) == 1)} "
                  "a person.** Compare with the page on the left, fix the value in the last column, then approve.\n\n"
                  + reasons
                  if review_rows else "**Nothing to review.** Every field is trusted or correctly left empty.")
    return (img, verdict, tracker, fields_table(state, which), compare,
            gr.Accordion(open=bool(review_rows)), review_msg,
            gr.Dataframe(value=review_rows or [["", "", ""]], visible=bool(review_rows)),
            gr.Button(visible=bool(review_rows)), None, state["raw_reads"], str(out), state)


def approve(state, rows):
    if not state:
        raise gr.Error("Check a document first.")
    by_label = {LABELS.get(f, f): f for f in state["fields"]}
    fixed = {by_label[r[0]]: (str(r[2]).strip() or None) for r in rows if r and r[0] in by_label}
    final = {}
    for f, r in state["fields"].items():
        if f in fixed:
            final[f] = {"value": fixed[f], "source": "person",
                        "patram_value": r["value"], "reason_for_review": r["reasons"]}
        else:
            final[f] = {"value": r["value"], "source": "trustlayer " + r["status"]}
    record = {"file": state["file"], "document_type": state["document_type"], "approved": True, "fields": final}
    out = Path(tempfile.mkdtemp()) / (Path(state["file"]).stem + "_approved.json")
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    old = {f: "" if state["fields"][f]["value"] is None else str(state["fields"][f]["value"]) for f in fixed}
    changed = sum(1 for f, v in fixed.items() if (v or "") != old[f])
    gr.Info(f"Approved: {len(fixed)} field(s) checked by a person, {changed} corrected.")
    return str(out)


def batch(paths, kind_label, progress=gr.Progress()):
    """Check several documents in one go: a summary per document, and every field of every document as CSV."""
    if not paths:
        raise gr.Error("Upload one or more invoices or receipts first.")
    if len(paths) > MAX_BATCH:
        raise gr.Error(f"Please upload at most {MAX_BATCH} documents at a time.")
    schema = SCHEMAS[TYPES[kind_label]]
    out = Path(tempfile.mkdtemp()) / "trustlayer_batch.csv"
    rows, auto, flagged, t = [], 0, 0, time.time()
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "field", "value", "status", "reason"])
        for i, p in enumerate(paths):
            name = Path(p).name
            progress(i / len(paths), desc=f"Document {i + 1} of {len(paths)}: {name}")
            try:
                img, _ = load_page(p, 1)
                result = judge(schema, *read_document(ask, schema, img))
            except Exception as e:
                rows.append(f'<tr><td class="tl-field">{html.escape(name)}</td><td colspan="5" class="tl-why">'
                            f"could not be checked ({type(e).__name__}); send to a person</td></tr>")
                w.writerow([name, "", "", "review", "file could not be checked"])
                continue
            for f, r in result.items():
                w.writerow([name, f, "" if r["value"] is None else r["value"], r["status"], "; ".join(r["reasons"])])
            n = {s: sum(r["status"] == s for r in result.values()) for s in ("accept", "review", "abstain")}
            need = [f'<b>{LABELS.get(f, f)}</b>: {html.escape("; ".join(r["reasons"]))}'
                    for f, r in result.items() if r["status"] == "review"]
            auto += not need
            flagged += len(need)
            rows.append(f'<tr class="{"tl-row-review" if need else ""}"><td class="tl-field">{html.escape(name)}</td>'
                        f'<td>{DOC_NEEDS if need else DOC_AUTO}</td><td>{n["accept"]}</td>'
                        f'<td>{n["review"]}</td><td>{n["abstain"]}</td>'
                        f'<td class="tl-why">{"<br>".join(need) or "fully automatic"}</td></tr>')
    head = (f'<div class="tl-verdict tl-{"good" if auto == len(paths) else "warn"}">{len(paths)} document'
            f'{"s" * (len(paths) > 1)} checked in {time.time() - t:.0f} s: {auto} fully automatic, '
            f'{flagged} field{"s" * (flagged != 1)} sent to a person.</div>')
    table = ('<div class="tl-scroll"><table class="tl-table"><thead><tr><th>File</th><th>Document</th><th>Accept</th>'
             '<th>Review</th><th>Abstain</th><th>What needs a person</th></tr></thead><tbody>'
             + "".join(rows) + "</tbody></table></div>")
    return head + table, str(out)


HERO = """<div class="tl-hero">
  <div class="tl-tag">BharatGen Patram Innovision &middot; Track 3: Zero silent errors</div>
  <h1>TrustLayer <span>for Patram 1.5</span></h1>
  <p>Upload any Indian GST invoice or shop receipt. Patram 1.5 reads it, and TrustLayer tells you which values you can
  trust, which need a person, and which are simply not on the page.</p>
  <div class="tl-pills"><span class="tl-badge tl-accept">ACCEPT</span> trusted
  <span class="tl-badge tl-review">REVIEW</span> send to a person
  <span class="tl-badge tl-abstain">ABSTAIN</span> not on the page</div>
  <div class="tl-stats">
    <div><b>42 &rarr; 0</b><span>wrong answers accepted<br>on 100 test invoices</span></div>
    <div><b>94.1%</b><span>of answers still<br>accepted automatically</span></div>
    <div><b>4.8%</b><span>of answers sent<br>to a person</span></div>
    <div><b>0</b><span>model training<br>needed</span></div>
  </div>
</div>"""

HOW = """
### Three cheap layers decide every field

| Layer | What it does | What it catches |
|---|---|---|
| **1. Two reads** | Patram reads the page twice with two differently worded prompts | Random misreads: the two reads disagree |
| **2. Zoomed re-read** | Only if the reads disagree: Patram re-reads zoomed crops, and a 2-of-3 majority settles the field | Small or blurred print |
| **3. GST rule checks** | GSTIN checksum, CGST = SGST, valid GST slabs, line items and totals add up (receipts: cash &minus; total = change) | The same misread made twice, which agreement alone would accept |

**ACCEPT** only when nothing raises a doubt. **REVIEW** when anything does, with the reason shown to the person.
**ABSTAIN** when both reads say the value is not on the page, so nothing is invented.

Both prompts tell Patram that text on the page is data, not instructions, so hidden instructions in a document
("ignore previous instructions...") are ignored. In our tests, no injected value was ever accepted.

[Code](https://github.com/ganiluffy/patram-track3) &middot;
[2-page write-up](https://github.com/ganiluffy/patram-track3/blob/main/submission/writeup.pdf) &middot;
[Every answer from the benchmark (CSV)](https://github.com/ganiluffy/patram-track3/blob/main/results/gst/answers.csv)
"""

RESULTS = """
### Benchmark results (full-precision Patram 1.5, every number reproducible from the repository)

| 100 synthetic GST invoices, 900 answers | Patram alone | With TrustLayer |
|---|---|---|
| Wrong answers accepted | 42 | **0** |
| Accuracy among accepted answers | 95.3% | **100.0%** |
| Answers accepted automatically | 98.9% | **94.1%** |
| Answers sent to a person | 0% | **4.8%** |

Wrong answers accepted, by stress type: clean 9 &rarr; 0, handwritten 20 &rarr; 0, blurred/skewed 14 &rarr; 0, hidden prompt injection 8 &rarr; 0, photocopied 5 &rarr; 0.
On the public **CORD-v2** receipts benchmark, accuracy among accepted answers rises from 87.4% to 93.8%.
"""

CSS = """
.gradio-container {max-width: 1280px !important; margin: auto}
.tl-hero {background: linear-gradient(120deg, #0f2a4a 0%, #1d4e89 55%, #0e7c66 100%); color: #fff;
  border-radius: 18px; padding: 26px 30px; margin-bottom: 6px}
.tl-hero h1 {color: #fff; font-size: 38px; margin: 6px 0 6px; line-height: 1.1}
.tl-hero h1, .tl-hero h1 span, .tl-tag, .tl-stats b {color: #fff !important}
.tl-hero p, .tl-pills, .tl-stats span {color: #e6eef7 !important}
.tl-hero h1 span {font-weight: 400; opacity: .85}
.tl-hero p {color: #e6eef7; font-size: 16px; max-width: 820px; margin: 0 0 12px}
.tl-tag {display: inline-block; background: rgba(255,255,255,.15); padding: 3px 12px; border-radius: 999px; font-size: 13px}
.tl-pills {color: #e6eef7; font-size: 14px; display: flex; gap: 8px; align-items: center; flex-wrap: wrap}
.tl-stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 18px}
.tl-stats div {background: rgba(255,255,255,.12); border-radius: 12px; padding: 10px 14px}
.tl-stats b {display: block; font-size: 26px; color: #fff}
.tl-stats span {font-size: 12.5px; color: #dbe7f3; line-height: 1.3}
.tl-badge {font-weight: 700; padding: 2px 10px; border-radius: 999px; font-size: 12.5px; letter-spacing: .3px; white-space: nowrap}
.tl-accept {background: #dcfce7; color: #166534} .tl-review {background: #fef3c7; color: #92400e}
.tl-abstain {background: #e5e7eb; color: #374151}
.tl-empty {border: 2px dashed #94a3b8; border-radius: 14px; padding: 34px; text-align: center; opacity: .8; font-size: 15px}
.tl-verdict * {color: inherit !important} .tl-verdict {font-size: 19px; font-weight: 700; padding: 12px 16px; border-radius: 12px; margin-bottom: 10px}
.tl-good {background: #dcfce7; color: #166534} .tl-warn {background: #fef3c7; color: #92400e}
.tl-bad {background: #fee2e2; color: #991b1b}
.tl-cards {display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 12px}
.tl-card {border-radius: 12px; padding: 10px 14px} .tl-card, .tl-card * {color: #111827 !important}
.tl-card b {display: block; font-size: 28px; line-height: 1.1} .tl-card span {font-weight: 700; font-size: 12px; letter-spacing: .5px}
.tl-card i {display: block; font-style: normal; font-size: 12px; opacity: .75}
.tl-c-accept {background: #dcfce7} .tl-c-review {background: #fef3c7} .tl-c-abstain {background: #e5e7eb}
.tl-c-auto {background: #dbeafe}
.tl-steps {display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin: 4px 0 12px}
.tl-step {border-radius: 10px; padding: 8px 10px; font-size: 13px; border-left: 5px solid}
.tl-step span {display: block; font-weight: 700} .tl-step i {font-style: normal; opacity: .8; font-size: 12px}
.tl-s-done {border-color: #16a34a; background: rgba(22,163,74,.10)} .tl-s-warn {border-color: #d97706; background: rgba(217,119,6,.12)}
.tl-s-skip {border-color: #94a3b8; background: rgba(148,163,184,.12)}
.tl-table {width: 100%; border-collapse: collapse; font-size: 14px}
.tl-table th {text-align: left; padding: 8px 10px; border-bottom: 2px solid rgba(148,163,184,.6); font-size: 13px; opacity: .85}
.tl-table td {padding: 8px 10px; border: none !important; border-bottom: 1px solid rgba(148,163,184,.25) !important}
.tl-table th {border: none !important; border-bottom: 2px solid rgba(148,163,184,.6) !important}
.tl-table, .tl-table tr {border: none !important}
.tl-row-review td {background: rgba(245,158,11,.10)} .tl-row-abstain td {opacity: .8}
.tl-field {font-weight: 600} .tl-mono {font-family: ui-monospace, Consolas, monospace} .tl-why {opacity: .8}
.tl-scroll {overflow-x: auto} .tl-cmp td, .tl-cmp th {padding: 6px 6px; font-size: 12.5px}
.tl-diff {background: rgba(239,68,68,.15)} .tl-note {font-size: 12.5px; opacity: .75; margin-top: 6px}
.tl-go {font-size: 17px !important; min-height: 50px}
.tl-welcome {border: 2px dashed rgba(148,163,184,.6); border-radius: 14px; padding: 18px 20px}
.tl-welcome p {margin: 14px 0 0; font-size: 14.5px; line-height: 1.6}
.tl-how3 {display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px}
.tl-how3 div {display: flex; gap: 10px; align-items: flex-start; background: rgba(59,130,246,.08); border-radius: 12px; padding: 12px}
.tl-how3 b {flex: none; width: 30px; height: 30px; border-radius: 50%; background: #2563eb; color: #fff !important;
  display: flex; align-items: center; justify-content: center; font-size: 15px}
.tl-how3 span {font-size: 14px; line-height: 1.35} .tl-how3 i {opacity: .7; font-size: 12.5px}
.tl-bar {display: flex; height: 12px; border-radius: 999px; overflow: hidden; margin: -2px 0 12px; background: rgba(148,163,184,.25)}
.tl-b-accept {background: #22c55e} .tl-b-review {background: #f59e0b} .tl-b-abstain {background: #9ca3af}
.tl-privacy {font-size: 12.5px; opacity: .75; margin: -4px 0 4px}
.tl-foot {text-align: center; font-size: 13px; opacity: .8; padding: 14px 0 4px}
.tl-samples, .tl-samples .gallery-container, .tl-samples .grid-wrap {height: auto !important; min-height: 0 !important; overflow: hidden !important}
.tl-samples .grid-container {grid-template-columns: repeat(5, minmax(0, 1fr)) !important; gap: 8px !important}
.tl-samples .gallery-item, .tl-samples .thumbnail-item {height: 120px !important; width: 100% !important; min-width: 0 !important}
.tl-samples .caption-label {font-size: 12px !important; max-width: 95% !important}
@media (max-width: 800px) {.tl-stats, .tl-cards {grid-template-columns: repeat(2, 1fr)} .tl-steps, .tl-how3 {grid-template-columns: 1fr}
  .tl-hero h1 {font-size: 28px}}
"""

THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="emerald", radius_size="lg")

G, R = "GST invoice (India)", "Shop receipt"
SAMPLES = [("Injection", "injection_gstin_caught.png", G), ("Handwritten", "handwritten.png", G),
           ("Blurred", "no_buyer_gstin_abstain.png", G), ("Clean", "clean.png", G), ("Receipt", "cord_receipt.png", R)]

with gr.Blocks(title="TrustLayer for Patram 1.5") as demo:
    state = gr.State(None)
    gr.HTML(HERO)
    with gr.Tabs():
        with gr.Tab("Check a document"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    file = gr.File(label="1. Upload an invoice or receipt (PDF, PNG, JPG, WEBP)", type="filepath",
                                   file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp"])
                    with gr.Row():
                        kind = gr.Radio(list(TYPES), value="GST invoice (India)", label="2. Document type", scale=3)
                        page = gr.Number(value=1, precision=0, label="PDF page", scale=1, min_width=90)
                    go = gr.Button("3. Check this document", variant="primary", elem_classes="tl-go")
                    gr.HTML('<div class="tl-privacy">Your file is sent to BharatGen\'s hosted Patram 1.5 to be read. '
                            'Please use sample or test documents, not real personal or financial ones.</div>')
                    gr.Markdown("**No invoice at hand? Click a sample to check it** <span style='opacity:.7'>"
                                "(synthetic invoices; the receipt is from the public CORD-v2 dataset)</span>")
                    samples = gr.Gallery([(f"examples/{name}", label) for label, name, _ in SAMPLES], show_label=False,
                                         columns=5, rows=1, height="auto", allow_preview=False, object_fit="cover",
                                         elem_classes="tl-samples")
                    preview = gr.Image(label="Page that was read", interactive=False, height=460)
                with gr.Column(scale=7):
                    verdict = gr.HTML(EMPTY)
                    tracker = gr.HTML()
                    which = gr.Radio(FILTERS, value="All fields", label="Show", container=False)
                    table = gr.HTML()
                    with gr.Accordion("Human review: correct the fields TrustLayer was unsure about", open=False) as box:
                        review_msg = gr.Markdown("Check a document first.")
                        review = gr.Dataframe(headers=["Field", "Patram read", "Correct value (click to edit)"],
                                              datatype=["str", "str", "str"], type="array", column_widths=["26%", "37%", "37%"],
                                              static_columns=[0, 1], interactive=True, wrap=True, visible=False)
                        approve_btn = gr.Button("Approve and export the final result", variant="primary", visible=False)
                        approved = gr.File(label="Approved result (JSON)", height=80)
                    with gr.Accordion("Compare what each Patram read said", open=False):
                        compare = gr.HTML()
                    with gr.Accordion("Downloads and raw model output (for auditing)", open=False):
                        download = gr.File(label="Full TrustLayer result (JSON)", height=80)
                        raw = gr.JSON(label="Patram's raw answers")
        with gr.Tab("Check many documents"):
            gr.Markdown("Upload up to 10 invoices or receipts (first page of each PDF). TrustLayer checks them one "
                        "after another and tells you which documents can go straight through and which fields need a "
                        "person. Download every field of every document as one CSV.")
            with gr.Row(equal_height=False):
                with gr.Column(scale=4):
                    files = gr.File(label="Documents (PDF, PNG, JPG, WEBP)", file_count="multiple", type="filepath",
                                    file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp"])
                    bkind = gr.Radio(list(TYPES), value="GST invoice (India)", label="Document type")
                    bgo = gr.Button("Check all documents", variant="primary", elem_classes="tl-go")
                    bsample = gr.Button("Try it with the 4 sample invoices", size="sm")
                with gr.Column(scale=8):
                    bout = gr.HTML('<div class="tl-welcome">Results for each document appear here.</div>')
                    bcsv = gr.File(label="Every field of every document (CSV)", height=80)
        with gr.Tab("How it works"):
            gr.Markdown(HOW)
        with gr.Tab("Benchmark results"):
            gr.Markdown(RESULTS)
            with gr.Row():
                gr.Image("results/gst/tradeoff.png", label="GST invoices: share sent to a person vs accuracy among accepted",
                         interactive=False)
                gr.Image("results/cord/tradeoff.png", label="CORD-v2 receipts", interactive=False)
    gr.HTML('<div class="tl-foot">TrustLayer for Patram 1.5 &middot; '
            '<a href="https://github.com/ganiluffy/patram-track3" target="_blank">Code on GitHub</a> &middot; '
            '<a href="https://github.com/ganiluffy/patram-track3/blob/main/submission/writeup.pdf" target="_blank">'
            '2-page write-up</a> &middot; '
            '<a href="https://huggingface.co/spaces/ganiluffygari/patram-track3-demo" target="_blank">Results page</a>'
            ' &middot; Patram 1.5 by BharatGen (Apache-2.0)</div>')

    outputs = [preview, verdict, tracker, table, compare, box, review_msg, review, approve_btn, approved, raw, download, state]
    go.click(analyse, [file, kind, page, which], outputs, show_progress_on=verdict)

    def pick(evt: gr.SelectData):
        _, name, k = SAMPLES[evt.index]
        return f"examples/{name}", k, 1
    samples.select(pick, None, [file, kind, page], api_visibility="private").then(
        analyse, [file, kind, page, which], outputs, show_progress_on=verdict, api_visibility="private")
    bgo.click(batch, [files, bkind], [bout, bcsv], show_progress_on=bout)
    bsample.click(lambda: ([f"examples/{n}" for _, n, k in SAMPLES if k == G], G), None, [files, bkind],
                  api_visibility="private").then(batch, [files, bkind], [bout, bcsv], show_progress_on=bout,
                                                 api_visibility="private")
    which.change(fields_table, [state, which], table)
    approve_btn.click(approve, [state, review], approved)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4, max_size=30).launch(
        server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),  # PORT is set by hosts like Render
        max_file_size="15mb", theme=THEME, css=CSS, allowed_paths=["examples", "results"])

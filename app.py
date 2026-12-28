"""Web demo: upload a document, every field comes back as ACCEPT / REVIEW / ABSTAIN.
Runs on a free CPU Hugging Face Space: set the PATRAM_API_KEY secret (hosted Patram 1.5 API)."""
from pathlib import Path

import gradio as gr

from core import SCHEMAS, judge
from pipeline import load_patram, read_document

ask = load_patram()


def run(img, kind):
    if img is None:
        raise gr.Error("Upload a document image first.")
    a, b, crops = read_document(ask, SCHEMAS[kind], img.convert("RGB"))
    return [[f, "" if r["value"] is None else str(r["value"]), r["status"].upper(), "; ".join(r["reasons"])]
            for f, r in judge(SCHEMAS[kind], a, b, crops).items()]


examples = [[str(p), "cord" if p.name.startswith("cord") else "gst"] for p in sorted(Path("examples").glob("*.png"))]
gr.Interface(
    run,
    [gr.Image(type="pil", label="Document"), gr.Radio(["gst", "cord"], value="gst", label="Document type")],
    gr.Dataframe(headers=["field", "value", "status", "why"], label="Every field with a status"),
    title="Patram 1.5: zero silent errors",
    description="Patram reads the page twice with different prompts, re-reads zoomed crops when they disagree, "
                "and checks GSTIN checksums and tax arithmetic. ACCEPT = trusted, REVIEW = send to a person, "
                "ABSTAIN = not on the page. Example invoices are synthetic.",
    examples=examples,
    cache_examples=False,
).launch()

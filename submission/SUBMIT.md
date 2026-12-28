# Submission kit: TrustLayer for Patram 1.5

## Form fields
| Form field | What to put |
|---|---|
| Title | `TrustLayer for Patram 1.5: Zero Silent Errors in Indian Invoice Extraction` |
| Description | text below |
| Theme | Track 3 (Zero silent errors) |
| Snapshots | `submission/snapshots/`: 7_live_prototype, 8_batch_mode, 3_tradeoff, 2_results, 4_failures, 6_example_invoice, 1_title |
| Video URL | your unlisted YouTube link (`submission/patram_track3_video.mp4`, 2:54) |
| Presentation | `submission/slides.pdf` |
| Demo Link | https://patram-track3.onrender.com (live prototype); backup: https://huggingface.co/spaces/ganiluffygari/patram-track3-demo |
| Repository URL | https://github.com/ganiluffy/patram-track3 |
| Source Code | `submission/patram-track3-source.zip` |
| Instructions to Run | text below |
| Additional File | `submission/writeup.zip` (the 2-page write-up; this field only takes zip/7z/rar) |

## Description (paste)
TrustLayer makes Patram 1.5 tell you when not to trust it.

THE PROBLEM
Patram 1.5 reads invoices well (about 95% of fields correct), but on its own it gives no sign of which answers are wrong. On our 100 GST invoices it accepted 42 wrong answers (wrong GSTINs, wrong amounts) with full confidence. An accounts team cannot use a model that is silently wrong.

OUR SOLUTION
Every extracted field comes back with a status:
- ACCEPT: trusted, no human needed
- REVIEW: send to a person, with the reason
- ABSTAIN: the value is not on the page, so we don't invent one

HOW IT WORKS (three cheap layers, no training)
1. Two reads: Patram reads the page twice with differently worded prompts. If the reads disagree, the field is not trusted.
2. Field checks: GSTIN checksum, CGST = SGST, valid GST slabs, line-item and total arithmetic.
3. Crop tiebreak: only when the reads disagree, Patram re-reads zoomed crops, and a 2-of-3 majority settles the field.

RESULTS (full-precision Patram 1.5 via BharatGen's API)
- 100 synthetic GST invoices (clean, blurred, photocopied, handwritten, hidden prompt injection): wrong accepted answers drop from 42 to 0, 94.1% of answers are still accepted automatically, and only 4.8% go to a person.
- Public CORD-v2 benchmark (100 receipts): accuracy among accepted answers rises from 87.4% to 93.8%.
- Six variants measured as a trade-off curve: share sent to a person vs accuracy among accepted answers.

FAILURES WE FOUND (shown honestly)
- Patram misread one GSTIN letter the same way in both reads. Only the checksum caught it.
- A zoomed crop obeyed a hidden instruction in the document. The majority vote kept it out.
- The crop tiebreak hurts on receipts, so the best setting depends on the document type.

LIVE PROTOTYPE
Upload any GST invoice or shop receipt (PDF, scan or phone photo). Every field comes back with its status and reason, a trust bar and step tracker show what each layer found, a person corrects the REVIEW fields in the app, and "Approve and export" saves a JSON that marks each value as from TrustLayer or from the person. Batch mode checks up to 10 documents at once and exports every field as one CSV.

All raw model outputs and labels are saved in the repo, so every number can be re-scored without the model.

Code: https://github.com/ganiluffy/patram-track3
Live prototype: https://patram-track3.onrender.com
Results page: https://huggingface.co/spaces/ganiluffygari/patram-track3-demo
Write-up: https://github.com/ganiluffy/patram-track3/blob/main/submission/writeup.pdf

## Instructions to Run (paste)
```
git clone https://github.com/ganiluffy/patram-track3
cd patram-track3
pip install pillow datasets matplotlib
# Model access: BharatGen hosted API (no GPU)
#   set PATRAM_API_KEY=<your key>   (PowerShell: $env:PATRAM_API_KEY="<your key>")
# or your own GPU: pip install -r requirements.txt, set HF_TOKEN, accept access on the model page
python test_local.py                              # self-check, no model needed
python pipeline.py examples/injection_gstin_caught.png   # one document, every field with a status
python gen_invoices.py --n 100 --out data/gst --seed 1   # stress-test set
python cord.py --out data/cord                    # CORD-v2 public benchmark
python evaluate.py --type gst  --data data/gst  --out results/gst
python evaluate.py --type cord --data data/cord --out results/cord
# Re-score every number from the saved model outputs and labels, no model or key needed:
python evaluate.py --type gst --data results/gst --out results/gst --score-only
# Live prototype (web app) at http://localhost:7860:
pip install -r requirements-demo.txt
python app.py
```

---

## Video
`submission/patram_track3_video.mp4` (under 3 minutes, 1080p, narrated): problem, method, the live prototype on a
handwritten invoice, batch mode, results, trade-off, CORD benchmark, failures, and the live link. Upload it to YouTube
as **Unlisted** and paste the link in the form.

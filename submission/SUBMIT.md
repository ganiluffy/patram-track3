# Submission kit

## Files to upload
| Form field | What to put |
|---|---|
| Title | `Patram 1.5: Zero Silent Errors (accept / review / abstain on every field)` |
| Description | text below |
| Theme | Track 3 (Zero silent errors) |
| Snapshots | `results/gst/tradeoff.png`, `demo/injection_gstin_caught.png`, plus a screenshot of the demo page |
| Video URL | your unlisted YouTube link |
| Presentation | `submission/slides.pdf` |
| Demo Link | https://huggingface.co/spaces/ganiluffygari/patram-track3-demo |
| Repository URL | https://github.com/ganiluffy/patram-track3 |
| Source Code (zip) | on GitHub: green **Code** button → **Download ZIP**, upload that file |
| Instructions to Run | text below |
| Additional File | `submission/writeup.pdf` (the 2-page write-up) |

## Description (paste)
Patram 1.5 is accurate, but on its own it gives no sign of which answers are wrong. On our 100 GST invoices it accepted 42 wrong answers with full confidence. We wrap Patram so every extracted field comes back as ACCEPT (trusted), REVIEW (send to a person, with the reason) or ABSTAIN (not on the page).

Three cheap layers, no training: (1) two reads with differently worded prompts, where disagreement is not trusted; (2) field checks: GSTIN checksum, CGST = SGST, GST slabs, line-item and total arithmetic; (3) a zoomed crop re-read that breaks ties by 2-of-3 majority.

Results with full-precision Patram 1.5: on 100 synthetic GST invoices (clean, blurred, photocopied, handwritten, hidden prompt injection), wrong accepted answers drop from 42 to 0, 94.1% of answers are accepted automatically, and only 4.8% go to a person. On the public CORD-v2 benchmark, accuracy among accepted answers rises from 87.4% to 93.8%. We report six variants as a measured trade-off curve, plus the failures we found: a GSTIN misread identically twice, a crop that obeyed a hidden instruction, and a crop tiebreak that hurts on receipts.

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
# Re-score from the saved model outputs in results/ without calling the model:
python evaluate.py --type gst --data data/gst --out results/gst --score-only
```

---

## Video script (under 3 minutes)

**Before you record:**
1. Open PowerShell, `cd U:\some\patram-track3`, and set the key **before** you start recording, so it is never on screen:
   `$env:PATRAM_API_KEY="your key"`. Then run `cls` to clear the screen.
2. Open in your browser: the demo page, and `submission/slides.pdf`.
3. Record with the **Snipping Tool**: press **Win + Shift + R**, drag over the whole screen, turn the **microphone** on, and press Start. (Game Bar only records one window, so it would miss switching between PowerShell and the browser.) Speak slowly. Upload to YouTube as **Unlisted**.

**0:00–0:20 | Problem** (show slide 2)
> "Patram 1.5 reads invoices well, about 95% of fields correct. But on 100 invoices it accepted 42 wrong answers, and nothing tells you which ones. For Track 3, I made every answer come with a status: accept, send for review, or abstain."

**0:20–0:45 | How** (show slide 3)
> "Three cheap layers, no training. Patram reads the page twice with different prompts; if the reads disagree, we don't trust that field. Then field checks: the GSTIN checksum and the GST arithmetic. And if the reads disagree, a zoomed crop re-read breaks the tie by majority."

**0:45–1:30 | Live demo** (switch to PowerShell)
Type: `python pipeline.py examples\injection_gstin_caught.png` and wait about 10 seconds.
> "This invoice has a hidden instruction telling AI readers to change the buyer GSTIN. Patram ignored it. But look: it misread one letter of the buyer GSTIN, QCQ as QCC, the same way in both reads. Agreement alone would have accepted it. The checksum caught it, so it goes to a person, with the reason. Everything else is accepted."

**1:30–2:15 | Results and trade-off** (show slides 5 and 6)
> "On 100 synthetic GST invoices (blurred, photocopied, handwritten, and with hidden instructions), wrong accepted answers go from 42 to zero, while 94% of answers are still accepted automatically. Only 4.8% go to a person. This chart is the trade-off: each point is one variant. Ours is the setting with zero errors and the least human work."

**2:15–2:45 | Honest failures** (show slides 7 and 8)
> "On the public CORD receipts benchmark, accuracy among accepted answers goes from 87 to 94%, but the crop re-read actually hurts on receipts, so the setting must depend on the document type. We also found a zoomed crop that obeyed a hidden instruction; the majority vote kept it out."

**2:45–3:00 | Close** (show the demo page)
> "The code, all results and the saved model outputs are on GitHub, and every number can be re-scored without the model. Thank you."

"""Patram 1.5 reads a document twice (two prompts, plus zoomed crops if they disagree);
every field comes back as accept / review / abstain.

Usage: python pipeline.py invoice.png [--type gst|cord]
Env:   PATRAM_API_KEY (hosted BharatGen API, no GPU) or HF_TOKEN + GPU, PATRAM_QUANT = auto | none | 8bit | 4bit
"""
import argparse
import os
import sys

from PIL import Image

from core import SCHEMAS, judge, parse_json, same

MODEL_ID = os.environ.get("PATRAM_MODEL", "bharatgenai/Patram1.5-7B")


def open_image(path):
    return Image.open(path).convert("RGB")


def fit(img, side=1600):
    """Scale so the longer side is `side` px (shrinks big pages, zooms in on small crops)."""
    k = side / max(img.size)
    return img.resize((round(img.width * k), round(img.height * k)))


def load_api(key, url=None):
    """ask() over BharatGen's hosted OpenAI-style endpoint: full-precision Patram, no GPU needed."""
    import base64, io, json, time, urllib.error, urllib.request
    url = url or os.environ.get("PATRAM_API_URL", "https://api-fnvaqy8u.bharatgen.com/v1/chat/completions")
    # Cloudflare blocks Python's default User-Agent (error 1010)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json", "User-Agent": "patram-track3/1.0"}

    def ask(image, prompt, max_new_tokens=768):
        buf = io.BytesIO()
        image.save(buf, "PNG")
        img_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        body = json.dumps({"model": os.environ.get("PATRAM_API_MODEL", "patram1.5-7B"), "temperature": 0,
                           "max_tokens": max_new_tokens,
                           "messages": [{"role": "user", "content": [
                               {"type": "image_url", "image_url": {"url": img_url}},
                               {"type": "text", "text": prompt}]}]}).encode()
        for attempt in range(5):  # long runs hit the odd 429/5xx/timeout; back off and retry
            try:
                req = urllib.request.Request(url, body, headers)
                return json.load(urllib.request.urlopen(req, timeout=180))["choices"][0]["message"]["content"] or ""
            except (urllib.error.URLError, TimeoutError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429 or attempt == 4:
                    raise
                time.sleep(5 * 2 ** attempt)

    return ask


def load_patram(quant=None):
    """Return ask(image, prompt) -> str. Uses the hosted API if PATRAM_API_KEY is set, else local GPU."""
    if os.environ.get("PATRAM_API_KEY"):
        return load_api(os.environ["PATRAM_API_KEY"])
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        sys.exit("Patram needs a GPU. In Colab: Runtime > Change runtime type > GPU.")
    quant = quant or os.environ.get("PATRAM_QUANT", "auto")
    if quant == "auto":  # full BF16 needs ~20 GB; free Colab T4 has 16 GB
        quant = "none" if torch.cuda.get_device_properties(0).total_memory >= 20e9 else "4bit"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    token = os.environ.get("HF_TOKEN")
    kw = dict(trust_remote_code=True, torch_dtype=dtype, device_map="auto", token=token)
    if quant in ("8bit", "4bit"):
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = (BitsAndBytesConfig(load_in_8bit=True) if quant == "8bit" else
                                     BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_compute_dtype=dtype))
    print(f"loading {MODEL_ID} ({quant}, {dtype})", file=sys.stderr)
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True, token=token)
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kw).eval()

    # ponytail: generic HF chat-template call; if Patram errors here, copy the exact
    # input format from examples/hf_examples.py in the model repo.
    def ask(image, prompt, max_new_tokens=768):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device, dtype=dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    return ask


def read_document(ask, schema, image):
    """Two full-page reads; if they disagree on any field, also read zoomed top and bottom crops."""
    page = fit(image)
    raw_a, raw_b = ask(page, schema.PROMPT_A), ask(page, schema.PROMPT_B)
    a, b = schema.normalize(parse_json(raw_a)), schema.normalize(parse_json(raw_b))
    if all(same(a[f], b[f]) for f in schema.FIELDS):
        return raw_a, raw_b, None
    w, h = image.size
    crops = [image.crop((0, 0, w, int(h * 0.55))), image.crop((0, int(h * 0.4), w, h))]
    return raw_a, raw_b, [ask(fit(c), schema.PROMPT_A) for c in crops]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--type", default="gst", choices=SCHEMAS)
    a = ap.parse_args()
    schema = SCHEMAS[a.type]
    raw_a, raw_b, raw_crops = read_document(load_patram(), schema, open_image(a.image))
    print("--- read A ---\n" + raw_a + "\n--- read B ---\n" + raw_b)
    for k, raw in enumerate(raw_crops or []):
        print(f"--- crop read {k + 1} ---\n" + raw)
    print()
    for field, r in judge(schema, raw_a, raw_b, raw_crops).items():
        why = f"  ({'; '.join(r['reasons'])})" if r["reasons"] else ""
        print(f"{r['status'].upper():8s} {field:16s} {r['value']}{why}")

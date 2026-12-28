"""Per-answer decision: every field gets status accept, review (send to a person) or abstain."""
import json
import re

import cord
import gst

SCHEMAS = {"gst": gst, "cord": cord}


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    # Patram sometimes echoes the prompt's hint into the key: "total (amount to pay)" -> "total"
    return {k.split("(")[0].strip(): v for k, v in d.items()} if isinstance(d, dict) else None


def same(x, y):
    if isinstance(x, float) and isinstance(y, float):
        return abs(x - y) <= 0.005
    return x == y


def merge_crops(raws):
    """Readings of the top and bottom crops -> one dict (top crop wins where both report a field)."""
    merged = {}
    for raw in reversed(raws or []):
        p = parse_json(raw)
        if isinstance(p, dict):
            merged.update({k: v for k, v in p.items() if v not in (None, "", [])})
    return merged or None


def judge(schema, raw_a, raw_b, raw_crops=None, use_checks=True, use_agree=True, use_crop=True, whole_doc=False):
    """Patram reads -> {field: {value, status, reasons}}.

    raw_a, raw_b: two reads of the whole page with different prompts.
    raw_crops:    reads of zoomed-in top and bottom crops, made only when A and B disagree.
                  If the crop read matches A or B on a field, that 2-of-3 majority settles it.
    abstain: Patram says the field is not printed / unreadable (only if its answer was valid JSON).
    review:  a field check failed for it, or the reads disagree with no majority.
    accept:  everything else.
    whole_doc: one doubtful field sends every field of the document to review (stricter).
    """
    pa, pb = parse_json(raw_a), parse_json(raw_b)
    a, b = schema.normalize(pa), schema.normalize(pb)
    c = schema.normalize(merge_crops(raw_crops)) if use_crop and use_agree and raw_crops else None
    value, disagree = dict(a), set()
    if use_agree:
        for f in schema.FIELDS:
            if same(a[f], b[f]):
                continue
            if c and c[f] is not None and (same(c[f], a[f]) or same(c[f], b[f])):
                value[f] = c[f]  # majority of three reads
            else:
                disagree.add(f)
    flags = {f: ["reads disagree, no majority"] if f in disagree else [] for f in schema.FIELDS}
    if use_checks:
        if pa is None:
            for f in flags:
                flags[f].append("no valid JSON")
        else:
            for msg, fields in schema.check(value):
                for f in fields:
                    flags[f].append(msg)
    if whole_doc and any(flags.values()):
        for f in flags:
            flags[f] = flags[f] or ["another field of this document is in doubt"]
    unreadable = use_checks and pa is None  # no usable answer at all: never call that "not on the page"
    out = {}
    for f in schema.FIELDS:
        if value[f] is None and f not in disagree and not unreadable:
            status = "abstain"
        elif flags[f]:
            status = "review"
        else:
            status = "accept"
        out[f] = {"value": value[f], "status": status, "reasons": flags[f]}
    return out

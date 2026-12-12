"""Receipt extraction schema, CORD v2 converters and field-level scorer.

Used unchanged by every notebook in this repo, so every model (prompted LLMs,
fine-tuned SLMs, the vision model and the GGUF builds) is scored by the same code
on the same 100 held-out CORD v2 test receipts.

Metrics returned by score():
    json_valid    share of outputs that parse into the Receipt schema
    subtotal_acc  exact-match accuracy of subtotal
    tax_acc       exact-match accuracy of tax
    total_acc     exact-match accuracy of total (headline metric)
    item_name_f1  F1 over normalised item names (multiset match)
Invalid outputs count as wrong on every field, and their gold items count as missed.
"""
import json, re
from pydantic import BaseModel, ValidationError


# ---------- 1. Target schema ----------
class Item(BaseModel):
    name: str
    qty: str | None = None
    price: float | None = None

class Receipt(BaseModel):
    items: list[Item] = []
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None


# ---------- 2. Helpers ----------
def to_number(s):
    """Price text -> float. Last '.' or ',' followed by 1-2 digits = decimal point;
    followed by 3 digits = thousands separator.
    '60.000'->60000, '17,00'->17.0, '170.00'->170.0, '1,234.56'->1234.56, 'Rp 25.000'->25000"""
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    if isinstance(s, list):
        return to_number(s[0]) if s else None
    t = re.sub(r"[^\d.,\-]", "", str(s))
    neg = t.startswith("-")
    t = t.strip("-")
    if not re.search(r"\d", t):
        return None
    m = re.search(r"[.,](\d+)$", t)
    if m and len(m.group(1)) in (1, 2):
        whole = re.sub(r"[.,]", "", t[:m.start()])
        val = float(f"{whole or 0}.{m.group(1)}")
    else:
        val = float(re.sub(r"[.,]", "", t))
    return -val if neg else val

def first(d, key):
    v = d.get(key) if isinstance(d, dict) else None
    if isinstance(v, list):
        v = v[0] if v else None
    return v

def as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


# ---------- 3. CORD ground truth -> target schema ----------
def cord_to_receipt(ground_truth: str) -> dict:
    gt = json.loads(ground_truth)["gt_parse"]
    items = []
    for m in as_list(gt.get("menu")):
        if not isinstance(m, dict) or not first(m, "nm"):
            continue
        items.append({"name": str(first(m, "nm")).strip(),
                      "qty": None if first(m, "cnt") is None else str(first(m, "cnt")).strip(),
                      "price": to_number(first(m, "price"))})
    sub, tot = gt.get("sub_total") or {}, gt.get("total") or {}
    if isinstance(sub, list): sub = sub[0] if sub else {}
    if isinstance(tot, list): tot = tot[0] if tot else {}
    return Receipt(items=items,
                   subtotal=to_number(first(sub, "subtotal_price")),
                   tax=to_number(first(sub, "tax_price")),
                   total=to_number(first(tot, "total_price"))).model_dump()


# ---------- 4. Receipt text (the input a text model reads) ----------
def cord_to_text(ground_truth: str) -> str:
    lines = json.loads(ground_truth).get("valid_line", [])
    rows = {}
    for line in lines:
        for w in line.get("words", []):
            rows.setdefault(w.get("row_id", 0), []).append(w["text"])
    return "\n".join(" ".join(ws) for _, ws in sorted(rows.items()))


# ---------- 5. Scorer ----------
def norm(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()

def score(preds: list[str], golds: list[dict]) -> dict:
    n = len(golds)
    valid = sub_ok = tax_ok = tot_ok = 0
    item_hits = item_gold = item_pred = 0
    for p, g in zip(preds, golds):
        try:
            r = Receipt.model_validate_json(p).model_dump()
        except (ValidationError, ValueError, TypeError):
            item_gold += len(g["items"])
            continue
        valid += 1
        sub_ok += r["subtotal"] == g["subtotal"]
        tax_ok += r["tax"] == g["tax"]
        tot_ok += r["total"] == g["total"]
        gold_names = [norm(i["name"]) for i in g["items"]]
        pred_names = [norm(i["name"]) for i in r["items"]]
        item_gold += len(gold_names); item_pred += len(pred_names)
        remaining = list(gold_names)
        for name in pred_names:
            if name in remaining:
                item_hits += 1; remaining.remove(name)
    prec = item_hits / item_pred if item_pred else 0.0
    rec = item_hits / item_gold if item_gold else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"json_valid": round(valid / n, 3),
            "subtotal_acc": round(sub_ok / n, 3),
            "tax_acc": round(tax_ok / n, 3),
            "total_acc": round(tot_ok / n, 3),
            "item_name_f1": round(f1, 3)}

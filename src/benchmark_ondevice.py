"""On-device benchmark: score the receipt extractor GGUF builds locally through Ollama.

Pulls each quantized build from Hugging Face, runs it on the 100 held-out CORD v2
receipts, and scores it with the same rules as src/receipt_scoring.py. Writes one
CSV row per (build, prompt mode) plus raw predictions, so the shipped artifact is
measured on the target hardware rather than assumed to match the GPU score.

Usage:
    python3 src/benchmark_ondevice.py path/to/cord_test_gold.jsonl [--raw] [--only Q4_K_M,Q8_0]
      --raw   send the exact training prompt format (bypasses Ollama's chat template)
      --only  run only these builds; other rows already in the CSV are kept
Requires: Ollama running locally. Standard library only.
Output:   ./results/gguf_benchmark_results.csv and ./results/gguf_predictions_<build>_<mode>.jsonl
"""
import json, os, re, sys, time, csv, urllib.request, urllib.error

REPO = "hf.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF"
QUANTS = ["Q8_0", "Q4_K_M", "Q2_K"]          # big -> small
OLLAMA = "http://localhost:11434"
ARGS = sys.argv[1:]
RAW = "--raw" in ARGS
if "--only" in ARGS: QUANTS = ARGS[ARGS.index("--only") + 1].split(",")
POS = [a for i, a in enumerate(ARGS) if not a.startswith("--") and (i == 0 or ARGS[i-1] != "--only")]
GOLD = POS[0] if POS else "cord_test_gold.jsonl"
MODE = "raw" if RAW else "chat"
# Exactly what tok.apply_chat_template(..., enable_thinking=False) produced during training
TRAIN_TEMPLATE = "<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
OUT = "results"

PROMPT = """Extract the receipt below into JSON with exactly these keys:
{"items": [{"name": str, "qty": str or null, "price": number or null}], "subtotal": number or null, "tax": number or null, "total": number or null}
Rules: prices as plain numbers in the receipt's currency (60.000 means 60000); use null when a field is not on the receipt; copy item names as written. Return only the JSON.

Receipt:
{text}"""


# ---------- Ollama helpers ----------
def post(path, body, stream=False):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600) if stream else json.load(urllib.request.urlopen(req, timeout=600))

def pull(model):
    last = ""
    for line in post("/api/pull", {"model": model}, stream=True):
        d = json.loads(line)
        if "error" in d: raise SystemExit(f"Pull failed: {d['error']}")
        msg = d.get("status", "")
        if d.get("total"):
            msg += f" {100 * d.get('completed', 0) / d['total']:5.1f}%"
        if msg != last:
            print(f"\r   {msg:<60}", end="", flush=True); last = msg
    print()

OPTS = {"temperature": 0, "num_ctx": 4096, "num_predict": 512}
ERRORS = 0

def ask_once(model, text):
    prompt = PROMPT.replace("{text}", text)
    if RAW:
        d = post("/api/generate", {"model": model, "stream": False, "raw": True,
                                   "prompt": TRAIN_TEMPLATE.replace("{p}", prompt),
                                   "options": {**OPTS, "stop": ["<|im_end|>"]}})
        reply = d["response"]
    else:
        d = post("/api/chat", {"model": model, "stream": False, "think": False,
                               "messages": [{"role": "user", "content": prompt}], "options": OPTS})
        reply = d["message"]["content"]
    return reply, d.get("eval_count", 0), d.get("eval_duration", 1) / 1e9

def ask(model, text):
    """One retry; if Ollama still errors, log why and count the receipt as invalid instead of crashing."""
    global ERRORS
    for attempt in (1, 2):
        try:
            return ask_once(model, text)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="ignore")[:300]
            print(f"\n   ! Ollama error {e.code} (attempt {attempt}/2): {body}", flush=True)
            time.sleep(3)
    ERRORS += 1
    return "", 0, 0.0

def size_gb(model):
    for m in json.load(urllib.request.urlopen(OLLAMA + "/api/tags"))["models"]:
        if m["name"] == model or m["name"].startswith(model):
            return round(m["size"] / 1e9, 2)
    return None


# ---------- Scorer (same rules as src/receipt_scoring.py, no pydantic needed) ----------
def extract_json(reply):
    m = re.search(r"\{.*\}", reply, re.S)
    return m.group(0) if m else reply

def num(v):
    if v is None or isinstance(v, (int, float)) and not isinstance(v, bool): return v if v is None else float(v)
    if isinstance(v, str):
        try: return float(v)
        except ValueError: pass
    raise ValueError

def parse(p):
    d = json.loads(p)
    items = []
    for i in d.get("items") or []:
        if not isinstance(i, dict) or not isinstance(i.get("name"), str): raise ValueError
        items.append(i["name"])
    return {"items": items, "subtotal": num(d.get("subtotal")), "tax": num(d.get("tax")), "total": num(d.get("total"))}

def norm(s): return re.sub(r"\s+", " ", str(s).lower()).strip()

def score(preds, golds):
    n = len(golds); valid = sub = tax = tot = hits = ng = npred = 0
    for p, g in zip(preds, golds):
        try: r = parse(p)
        except Exception:
            ng += len(g["items"]); continue
        valid += 1
        sub += r["subtotal"] == g["subtotal"]; tax += r["tax"] == g["tax"]; tot += r["total"] == g["total"]
        gn = [norm(i["name"]) for i in g["items"]]; pn = [norm(x) for x in r["items"]]
        ng += len(gn); npred += len(pn); rem = list(gn)
        for x in pn:
            if x in rem: hits += 1; rem.remove(x)
    pr = hits / npred if npred else 0; rc = hits / ng if ng else 0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
    return {"json_valid": round(valid / n, 3), "subtotal_acc": round(sub / n, 3), "tax_acc": round(tax / n, 3),
            "total_acc": round(tot / n, 3), "item_name_f1": round(f1, 3)}


# ---------- Main ----------
def main():
    global ERRORS
    print("Step 1/4 · Checking Ollama and the gold file")
    try: urllib.request.urlopen(OLLAMA, timeout=5)
    except Exception: raise SystemExit("   Ollama is not reachable at " + OLLAMA + ". Start Ollama and retry.")
    if not os.path.exists(GOLD): raise SystemExit(f"   Gold file not found at {GOLD}. Build it with notebooks/01_gold_set_and_scorer.ipynb.")
    rows = [json.loads(l) for l in open(GOLD)]
    texts, golds = [r["text"] for r in rows], [r["gold"] for r in rows]
    os.makedirs(OUT, exist_ok=True)
    print(f"   OK · {len(rows)} gold receipts · results go to {OUT}")

    csv_path = f"{OUT}/gguf_benchmark_results.csv"
    old = list(csv.DictReader(open(csv_path))) if os.path.exists(csv_path) else []
    results = []
    print(f"   Mode: {MODE} · files: {', '.join(QUANTS)} · keeping {len(old)} earlier row(s) in the CSV")
    for qi, q in enumerate(QUANTS, 1):
        model = f"{REPO}:{q}"
        print(f"\nStep 2/4 · [{qi}/{len(QUANTS)}] Downloading {q}")
        pull(model)
        print(f"Step 3/4 · [{qi}/{len(QUANTS)}] Warm-up (loads the model into memory)")
        ask(model, texts[0])
        print(f"Step 4/4 · [{qi}/{len(QUANTS)}] Running {q} on {len(texts)} receipts")
        ERRORS = 0
        preds, toks, gen_s, t0 = [], 0, 0.0, time.time()
        for i, t in enumerate(texts, 1):
            reply, n_tok, sec = ask(model, t)
            preds.append(extract_json(reply)); toks += n_tok; gen_s += sec
            if i % 10 == 0 or i == len(texts):
                el = time.time() - t0
                print(f"   {i}/{len(texts)} ({100*i//len(texts)}%) · {el/i:.2f} s/receipt · ETA {el/i*(len(texts)-i):.0f}s", flush=True)
        s = {"model": q, "mode": MODE, "errors": ERRORS, "size_gb": size_gb(model), **score(preds, golds),
             "sec_per_receipt": round((time.time() - t0) / len(texts), 2),
             "tokens_per_sec": round(toks / gen_s, 1) if gen_s else None}
        results.append(s); print("   ", s)
        with open(f"{OUT}/gguf_predictions_{q}_{MODE}.jsonl", "w") as f:
            for i, p in enumerate(preds): f.write(json.dumps({"id": i, "pred": p}, ensure_ascii=False) + "\n")
        done = {(r["model"], r["mode"]) for r in results}
        keep = [r for r in old if (r.get("model"), r.get("mode", "chat")) not in done]
        for r in keep: r.setdefault("mode", "chat"); r.setdefault("errors", 0)
        allrows = keep + results
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()), extrasaction="ignore")
            w.writeheader(); w.writerows(allrows)

    print("\n================ RESULTS ================")
    print(f"{'model':<8}{'mode':<6}{'GB':>6}{'total':>7}{'items':>7}{'valid':>7}{'s/rcpt':>8}{'tok/s':>7}{'errors':>7}")
    for r in allrows:
        print(f"{r['model']:<8}{r.get('mode','chat'):<6}{r['size_gb'] or 0:>6}{r['total_acc']:>7}{r['item_name_f1']:>7}"
              f"{r['json_valid']:>7}{r['sec_per_receipt']:>8}{r['tokens_per_sec'] or 0:>7}{r.get('errors',0):>7}")
    print("Reference (LoRA adapter on GPU, Transformers): total 0.97 · items 0.869")
    print(f"Saved: {csv_path}")

if __name__ == "__main__":
    main()

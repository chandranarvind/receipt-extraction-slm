"""Publish the model cards for the four receipt-extraction models on Hugging Face.

Every number in the cards comes from the files in results/. The script replaces
README.md in each model repo that exists under the logged-in account and skips the rest.

Usage (after `pip install huggingface_hub` and `hf auth login`):
    python src/publish_model_cards.py                 # upload all four cards
    python src/publish_model_cards.py --dry-run       # print the cards, upload nothing
    python src/publish_model_cards.py --examples path/to/cord_test_gold.jsonl
                                                      # also write demo/examples.json
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true", help="print the cards instead of uploading them")
ap.add_argument("--examples", help="path to cord_test_gold.jsonl; writes three example receipts for demo/app.py")
args = ap.parse_args()

COMMON_LIMITS = """## Limitations
- Trained and tested on **Indonesian restaurant receipts** (CORD v2, rupiah). Other countries, currencies and layouts are untested.
- Most remaining errors are **payment lines**: the cash paid or change given read as the total.
- About 3% of CORD's own labels look wrong (27 of 800 training totals disagreed with a strong teacher model), so scores near 1.0 hit a label-noise ceiling.
- Scored on 100 receipts: each receipt is 1 percentage point, so differences under ~3 points are within noise."""

BASELINES = """| Model | Total | Subtotal | Tax | Item-name F1 |
|---|---|---|---|---|
| Do nothing (always null) | 0.05 | 0.35 | 0.59 | 0.000 |
| Qwen3-1.7B, no training | 0.69 | 0.59 | 0.81 | 0.584 |
| Claude Haiku 5.5 (prompted) | 0.91 | 0.93 | 0.97 | 0.854 |
| Claude Sonnet 5.5 (prompted) | 0.91 | 0.92 | 0.99 | 0.889 |"""

REPO_LINK = "Code, evaluation and technical report: [github.com/chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)"


def front(base, extra_tags=""):
    return f"""---
license: apache-2.0
base_model: {base}
datasets:
- naver-clova-ix/cord-v2
language:
- en
- id
pipeline_tag: text-generation
tags:
- receipt-extraction
- document-ai
- lora
- unsloth{extra_tags}
---
"""


PROMPT_BLOCK = """## Prompt used in training (use it exactly)
```
Extract the receipt below into JSON with exactly these keys:
{"items": [{"name": str, "qty": str or null, "price": number or null}], "subtotal": number or null, "tax": number or null, "total": number or null}
Rules: prices as plain numbers in the receipt's currency (60.000 means 60000); use null when a field is not on the receipt; copy item names as written. Return only the JSON.

Receipt:
{text}
```
Use the chat template with thinking off (`enable_thinking=False`) and greedy decoding."""

CARDS = {}

CARDS["chandranarvind/qwen3-1.7b-receipt-extractor"] = front("unsloth/Qwen3-1.7B") + f"""
# Qwen3-1.7B receipt extractor (LoRA)

Turns receipt **text** into structured JSON: items (name, qty, price), subtotal, tax, total.
A LoRA fine-tune of Qwen3-1.7B on 800 human-labelled CORD v2 receipts. It outscores prompted Claude Haiku 5.5 and Claude Sonnet 5.5 on total accuracy on the same held-out set.

{REPO_LINK}

**Run locally:** `ollama run hf.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF:Q4_K_M` · **Laptop build:** [GGUF](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF)

## Results on 100 held-out CORD test receipts
| Model | Total | Subtotal | Tax | Item-name F1 |
|---|---|---|---|---|
| **This model** | **0.97** | **0.97** | **0.98** | 0.869 |
{BASELINES.split(chr(10), 2)[2]}

Of its 3 wrong totals: 1 real error (cash line read as total), 1 wrong gold label, 1 ambiguous receipt.

## Training
- QLoRA via Unsloth: 4-bit base, rank 16, alpha 16, all attention + MLP projections, 2 epochs, lr 2e-4, effective batch 8, loss on the answer only.
- 800 examples, max 1,145 tokens; about 15 minutes on one T4 GPU.
- Ablations: 100 examples gave 0.93, 400 gave 0.95; rank 8 matched rank 16 within noise (0.96); 1 epoch gave 0.95; Llama-3.2-1B gave 0.94.
- Tried on top: GKD from a fine-tuned 8B (0.95), GRPO with rule rewards (0.97, no learning signal). Neither beat plain SFT.

{PROMPT_BLOCK}

## Usage
```python
from unsloth import FastLanguageModel
model, tok = FastLanguageModel.from_pretrained("chandranarvind/qwen3-1.7b-receipt-extractor", load_in_4bit=True)
```

{COMMON_LIMITS}
- Input is receipt **text**; this model was evaluated on CORD's clean OCR words, so a real OCR step will add errors.
"""

CARDS["chandranarvind/qwen3-1.7b-receipt-distilled-haiku"] = front("unsloth/Qwen3-1.7B", chr(10) + "- distillation") + f"""
# Qwen3-1.7B receipt extractor, distilled from Claude Haiku

Same task as [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor), but trained with **no human labels**:
Claude Haiku 5.5 labelled the 800 training receipts (black-box distillation), and the small model was trained on those labels.

{REPO_LINK}

## Results on 100 held-out CORD test receipts
| Model | Total | Item-name F1 | Training labels |
|---|---|---|---|
| Claude Haiku 5.5 (the teacher, prompted) | 0.91 | 0.854 | none |
| **This model (student)** | **0.95** | 0.844 | Haiku |
| Same recipe (rank 8) on human labels | 0.96 | 0.888 | Human |

The student **outscored its teacher** on totals: training on 800 consistent examples fixes the output format and the rupiah conventions more reliably than prompting alone.
Its 5 wrong totals were all hard receipts or bad gold labels.

## Training
QLoRA via Unsloth, rank 8, 2 epochs, 800 Haiku-labelled receipts, one T4 GPU.

{PROMPT_BLOCK}

{COMMON_LIMITS}
"""

CARDS["chandranarvind/qwen3-vl-2b-receipt-extractor"] = front("unsloth/Qwen3-VL-2B-Instruct", chr(10) + "- vision") + f"""
# Qwen3-VL-2B receipt extractor (image to JSON)

Reads a **receipt photo** directly (no OCR step) and returns items, subtotal, tax and total as JSON.
LoRA fine-tune of Qwen3-VL-2B on the 800 CORD v2 training images (resized to 1024 px on the longest side).

{REPO_LINK}

## Results on 100 held-out CORD test receipts
| Model | Input | Total | Subtotal | Tax | Item-name F1 | s/receipt (T4) |
|---|---|---|---|---|---|---|
| Qwen3-VL-2B, no training | image | 0.82 | 0.61 | 0.66 | 0.662 | 3.51 |
| **This model** | image | **0.91** | 0.93 | 0.90 | 0.806 | 3.09 |
| Text model (1.7B) | CORD OCR text | 0.97 | 0.97 | 0.98 | 0.869 | |

The text model scores higher, but it was given CORD's clean OCR words; this model has to read the photo itself.
All its real errors were payment-line confusion (cash paid, change, rounding).

## Training
QLoRA via Unsloth, rank 16, vision and language layers, 2 epochs, one T4 GPU.

## Limitations
- Indonesian restaurant receipts only (CORD v2); other layouts untested.
- Struggles with payment lines (cash / change / rounding) and very long receipts.
- 100-receipt test set: differences under ~3 points are within noise.
"""

CARDS["chandranarvind/qwen3-1.7b-receipt-extractor-GGUF"] = front(
    "chandranarvind/qwen3-1.7b-receipt-extractor", chr(10) + "- gguf" + chr(10) + "- ollama" + chr(10) + "- llama-cpp") + f"""
# Qwen3-1.7B receipt extractor: GGUF for laptops (Ollama / llama.cpp)

Quantized builds of [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor), benchmarked on an Apple Silicon MacBook Pro with Ollama.

{REPO_LINK}

## Which file to use
| File | Size | Total | Item-name F1 | s/receipt | tokens/s | Verdict |
|---|---|---|---|---|---|---|
| Q8_0 | 1.83 GB | 0.90 | 0.852 | 1.84 | 65 | Works |
| **Q4_K_M** | **1.11 GB** | **0.91** | 0.832 | **1.28** | **96** | **Use this** |
| Q2_K | 0.78 GB | 0.00 | 0.000 | 5.23 | 101 | Broken: 0/100 valid JSON, 12 endless loops |

Q8 and Q4 score the same, so 4-bit loses nothing measurable here. At 2-bit the 1.7B model cannot produce valid JSON at all.

**Known gap:** the original adapter scored 0.97 on a GPU; the GGUF builds score 0.90 to 0.91, and sending the exact training prompt format did not close the gap.
Likely cause: the adapter was trained on a 4-bit base (QLoRA) and merged into full 16-bit weights for export. Re-score whatever you deploy.

## Run it
```
ollama run hf.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF:Q4_K_M
```
Send the prompt below with thinking off (`"think": false`) and temperature 0.

{PROMPT_BLOCK}

{COMMON_LIMITS}
"""


def write_examples(gold_path, ids=(0, 5, 12)):
    rows = [json.loads(l) for l in open(gold_path)]
    examples = [[rows[i]["text"]] for i in ids]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo", "examples.json")
    with open(out, "w") as f:
        json.dump(examples, f, ensure_ascii=False, indent=1)
    print(f"[Demo] wrote {len(examples)} example receipts to {os.path.normpath(out)}")


if __name__ == "__main__":
    if args.examples:
        write_examples(args.examples)
    if args.dry_run:
        for repo, text in CARDS.items():
            print(f"\n===== {repo} =====\n{text}")
    else:
        from huggingface_hub import HfApi
        api = HfApi()   # uses the token saved by `hf auth login`
        user = api.whoami()["name"]
        mine = {m.id for m in api.list_models(author=user)}
        print(f"[Setup] Logged in as {user} · {len(CARDS)} model cards")
        for i, (repo, text) in enumerate(CARDS.items(), 1):
            if repo not in mine:
                print(f"  [{i}/{len(CARDS)}] SKIP {repo} (not on this account)")
                continue
            api.upload_file(path_or_fileobj=text.encode(), path_in_repo="README.md", repo_id=repo,
                            commit_message="Update model card")
            print(f"  [{i}/{len(CARDS)}] https://huggingface.co/{repo}", flush=True)

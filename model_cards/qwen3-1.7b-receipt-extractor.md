---
license: apache-2.0
base_model: unsloth/Qwen3-1.7B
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
- unsloth
- information-extraction
- structured-output
- json
- qwen3
---

![Receipt extraction at a glance](https://raw.githubusercontent.com/chandranarvind/receipt-extraction-slm/main/figures/at-a-glance.svg)

**Reads a receipt and returns its totals as clean JSON. This fine-tuned 1.7B model scores 0.97 total accuracy on 100 held-out receipts, above prompted Claude Haiku 5.5 and Claude Sonnet 5.5 (0.91).**

---

# Qwen3-1.7B receipt extractor (LoRA)

A LoRA adapter for Qwen3-1.7B that turns receipt **text** into structured JSON: line items (name, qty, price), subtotal, tax and total. On 100 held-out CORD v2 receipts it gets the total right **97%** of the time, ahead of prompted Claude Haiku 5.5 and Claude Sonnet 5.5 (both 91%), in a model small enough to run offline on a laptop.

- **Code, evaluation harness and raw predictions:** [github.com/chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)
- **Run it on a laptop:** [qwen3-1.7b-receipt-extractor-GGUF](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF) (`ollama run hf.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF:Q4_K_M`)
- **Related models:** [qwen3-1.7b-receipt-distilled-haiku](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-distilled-haiku) (same task, trained on LLM labels only), [qwen3-vl-2b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-vl-2b-receipt-extractor) (reads receipt photos directly)

## Goal

Structured extraction is one of the most common enterprise LLM workloads, and it is narrow and repetitive. The goal was to test whether a small, specialised model could match or beat a frontier LLM on this task while running privately on commodity hardware, keeping data in your own environment and removing the dependency on an external API. Success was defined before training: beat the frontier model's total accuracy on a frozen test set, with under 2B parameters, running locally.

## Results on 100 held-out CORD v2 test receipts

All models were scored by the same code, on the same 100 receipts, with the same prompt.

| Model | Total | Subtotal | Tax | Item-name F1 |
|---|---|---|---|---|
| **This model** | **0.97** | **0.97** | **0.98** | 0.869 |
| Do nothing (always null) | 0.05 | 0.35 | 0.59 | 0.000 |
| Qwen3-1.7B, no training | 0.69 | 0.59 | 0.81 | 0.584 |
| Claude Haiku 5.5 (prompted) | 0.91 | 0.93 | 0.97 | 0.854 |
| Claude Sonnet 5.5 (prompted) | 0.91 | 0.92 | 0.99 | 0.889 |

JSON validity: 100%. Of the 3 wrong totals, 1 is a real error (a cash line read as the total), 1 is a wrong gold label and 1 is a genuinely ambiguous receipt.

The "do nothing" row shows why total accuracy is the headline metric: most receipts carry no tax line, so always answering null already scores 0.59 on tax.

## How it was built

**Data.** 800 human-labelled training receipts from [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (Indonesian restaurant receipts, rupiah), converted to the JSON schema below. The 100-receipt test set was frozen, with its scorer, before any training.

**Method.** QLoRA supervised fine-tuning with Unsloth:

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen3-1.7B`, loaded in 4-bit |
| LoRA rank / alpha / dropout | 16 / 16 / 0 |
| Target modules | all attention and MLP projections (q, k, v, o, gate, up, down) |
| Epochs | 2 |
| Learning rate | 2e-4, 10 warmup steps |
| Effective batch size | 8 (2 per device x 4 gradient accumulation) |
| Max sequence length | 2,048 (longest training example: 1,145 tokens) |
| Loss | on the assistant answer only |
| Hardware | one T4 GPU, about 15 minutes |

**Ablations** (one factor changed at a time, same test set):

| Variant | Total accuracy |
|---|---|
| 100 training receipts | 0.93 |
| 400 training receipts | 0.95 |
| **800 training receipts (this model)** | **0.97** |
| 1 epoch instead of 2 | 0.95 |
| LoRA rank 8 instead of 16 | 0.96 (item-name F1 0.888) |
| Llama-3.2-1B as the base model | 0.94 |

Data volume was the biggest lever (4 points from 100 to 800 examples); rank and epochs moved accuracy by 1 to 2 points, which is within noise on 100 receipts.

**Stronger methods tested against plain SFT.** None beat this model:

| Method | Total | Item-name F1 |
|---|---|---|
| Fine-tuned Qwen3-8B (as a stronger teacher) | 0.96 | 0.873 |
| GKD (white-box distillation from the 8B) | 0.95 | 0.796 |
| GRPO with rule-based rewards, starting from this model | 0.97 | 0.867 |

GRPO produced zero reward variance: every sampled answer earned the same reward, so it had no signal to improve on. At 0.97 the remaining errors are mostly label noise, which leaves little headroom for larger models or reinforcement learning.

## Prompt used in training (use it exactly)
```
Extract the receipt below into JSON with exactly these keys:
{"items": [{"name": str, "qty": str or null, "price": number or null}], "subtotal": number or null, "tax": number or null, "total": number or null}
Rules: prices as plain numbers in the receipt's currency (60.000 means 60000); use null when a field is not on the receipt; copy item names as written. Return only the JSON.

Receipt:
{text}
```
Use the chat template with thinking off (`enable_thinking=False`) and greedy decoding.

## Usage
```python
from unsloth import FastLanguageModel
model, tok = FastLanguageModel.from_pretrained("chandranarvind/qwen3-1.7b-receipt-extractor", load_in_4bit=True)
```

For CPU or laptop inference, use the [GGUF build](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF), and note its measured accuracy (0.91 for Q4_K_M) before deploying it.

## Intended use

- Extracting line items and totals from receipt text produced by an OCR step, in pipelines where data should stay on your own hardware.
- A reference recipe for building narrow extraction models that compete with frontier LLMs on a well-defined schema.

Not intended for receipts outside the training distribution without re-evaluation, or as the sole control in financial reporting.

## Limitations

- Trained and tested on **Indonesian restaurant receipts** (CORD v2, rupiah). Other countries, currencies and layouts are untested.
- Most remaining errors are **payment lines**: the cash paid or change given read as the total.
- About 3% of CORD's own labels look wrong (27 of 800 training totals disagreed with a strong teacher model), so scores near 1.0 hit a label-noise ceiling.
- Scored on 100 receipts: each receipt is 1 percentage point, so differences under ~3 points are within noise. The headline gap over the frontier models (0.97 vs 0.91) is larger than that.
- Input is receipt **text**; this model was evaluated on CORD's clean OCR words, so a real OCR step will add errors.
- The quantized GGUF exports score lower than this adapter (0.91 vs 0.97); see the [GGUF card](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF).

## Links

- GitHub: [chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)
- Dataset: [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC-BY-4.0)

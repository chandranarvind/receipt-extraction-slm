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
- distillation
- information-extraction
- structured-output
- json
- qwen3
---

![Receipt extraction at a glance](https://raw.githubusercontent.com/chandranarvind/receipt-extraction-slm/main/figures/at-a-glance.svg)

**No human labels needed: this 1.7B student was trained only on Claude-generated labels and scored 0.95 total accuracy, beating its teacher (0.91).**

---

# Qwen3-1.7B receipt extractor, distilled from Claude Haiku

A LoRA adapter for Qwen3-1.7B that turns receipt text into structured JSON (line items, subtotal, tax, total), trained with **no human labels**. Claude Haiku 5.5 labelled the 800 training receipts (black-box distillation), and the 1.7B student learned from those labels. The student **outscored its own teacher** on totals: 0.95 vs 0.91 on 100 held-out CORD v2 receipts.

- **Code, evaluation harness, teacher labels and raw predictions:** [github.com/chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)
- **Same task, trained on human labels:** [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor) (0.97), with a laptop build at [qwen3-1.7b-receipt-extractor-GGUF](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF)

## Goal

Real projects rarely start with clean human labels. The goal of this model was to test whether a stronger LLM can replace the human labelling step entirely: label the training data with a frontier model, train a small model on those labels, and measure how much accuracy survives against a human-labelled test set.

## Results on 100 held-out CORD v2 test receipts

The test set uses CORD's human labels, so the teacher's labels never touch evaluation.

| Model | Total | Subtotal | Tax | Item-name F1 | Training labels from |
|---|---|---|---|---|---|
| Claude Haiku 5.5, prompted (the teacher) | 0.91 | 0.93 | 0.97 | 0.854 | n/a |
| **This model (student)** | **0.95** | 0.95 | 0.97 | 0.844 | Claude Haiku 5.5 |
| Same recipe (rank 8) on human labels | 0.96 | 0.98 | 0.98 | 0.888 | Humans (CORD) |
| [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor) (rank 16) | 0.97 | 0.97 | 0.98 | 0.869 | Humans (CORD) |

JSON validity: 100%. The student's 5 wrong totals were all hard receipts or bad gold labels.

**Why the student beats the teacher.** Training on 800 consistent examples locks in the output format and the rupiah conventions (for example, 60.000 meaning 60000) more reliably than a prompt does. Human labels still win by 1 to 2 points on totals: Haiku's labels disagreed with the human labels on 27 of the 800 training totals (about 3%), and that teacher error rate becomes the student's noise floor.

## How it was built

1. Claude Haiku 5.5 labelled all 800 CORD v2 training receipts, using the same prompt the student is trained on.
2. The student was trained on those labels with the same recipe as the human-label model, at the smaller adapter rank the ablations showed was sufficient.

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen3-1.7B`, loaded in 4-bit (QLoRA, Unsloth) |
| LoRA rank / alpha / dropout | 8 / 8 / 0 |
| Target modules | all attention and MLP projections (q, k, v, o, gate, up, down) |
| Epochs | 2 |
| Learning rate | 2e-4, 10 warmup steps |
| Effective batch size | 8 (2 per device x 4 gradient accumulation) |
| Max sequence length | 2,048 |
| Loss | on the assistant answer only |
| Hardware | one T4 GPU |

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
model, tok = FastLanguageModel.from_pretrained("chandranarvind/qwen3-1.7b-receipt-distilled-haiku", load_in_4bit=True)
```

## Intended use

- Evidence and a reference recipe for training narrow extraction models from LLM-generated labels when human labels are unavailable.
- Receipt-text extraction where the human-label model is not an option. If you can use human labels, prefer [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor).

## Limitations

- Trained and tested on **Indonesian restaurant receipts** (CORD v2, rupiah). Other countries, currencies and layouts are untested.
- Most remaining errors are **payment lines**: the cash paid or change given read as the total.
- About 3% of CORD's own labels look wrong (27 of 800 training totals disagreed with a strong teacher model), so scores near 1.0 hit a label-noise ceiling.
- Scored on 100 receipts: each receipt is 1 percentage point, so differences under ~3 points are within noise. The student-vs-teacher gap (0.95 vs 0.91) is at the edge of that; the student-vs-human-label gap (0.95 vs 0.96) is not significant.
- Input is receipt **text**; evaluation used CORD's clean OCR words, so a real OCR step will add errors.

## Links

- GitHub: [chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)
- Dataset: [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC-BY-4.0)

---
license: apache-2.0
base_model: unsloth/Qwen3-VL-2B-Instruct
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
- vision
- vision-language
- information-extraction
- structured-output
- json
- qwen3
---

![Receipt extraction at a glance](https://raw.githubusercontent.com/chandranarvind/receipt-extraction-slm/main/figures/at-a-glance.svg)

**Reads receipt photos directly: this 2B vision model goes from an image to structured totals in one step, with no separate text recognition stage to build or maintain.**

---

# Qwen3-VL-2B receipt extractor (image to JSON)

A LoRA adapter for Qwen3-VL-2B that reads a **receipt photo** directly and returns line items, subtotal, tax and total as JSON, with no separate OCR step. Fine-tuning lifted total accuracy from 0.82 to **0.91** on 100 held-out CORD v2 receipt images.

- **Code, evaluation harness and raw predictions:** [github.com/chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)
- **Text-input counterpart:** [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor) (0.97 on OCR text), with a laptop build at [qwen3-1.7b-receipt-extractor-GGUF](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF)

## Goal

A text extraction model needs an OCR pipeline in front of it, which adds a component to build, run and debug. The goal of this model was to measure how close a small vision-language model gets when it reads the image itself, so the trade-off between pipeline simplicity and accuracy is quantified rather than assumed.

## Results on 100 held-out CORD v2 test receipts

| Model | Input | Total | Subtotal | Tax | Item-name F1 | s/receipt (T4) |
|---|---|---|---|---|---|---|
| Qwen3-VL-2B, no training | image | 0.82 | 0.61 | 0.66 | 0.662 | 3.51 |
| **This model** | image | **0.91** | **0.93** | **0.90** | **0.806** | **3.09** |
| [Text model (1.7B)](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor) | CORD's OCR text | 0.97 | 0.97 | 0.98 | 0.869 | n/a |

JSON validity: 100%. The text model scores higher, but it was given CORD's clean OCR words, so the comparison flatters it; this model has to read the photo itself. Every real error this model made was payment-line confusion (cash paid, change due or rounding read as the total).

## How it was built

**Data.** The 800 CORD v2 training images, resized so the longest side is at most 1,024 px, paired with CORD's human labels converted to the JSON schema below.

**Method.** QLoRA supervised fine-tuning with Unsloth, adapting both the vision and language layers:

| Setting | Value |
|---|---|
| Base model | Qwen3-VL-2B-Instruct (`unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit`) |
| Layers adapted | vision and language; attention and MLP modules |
| LoRA rank / alpha / dropout | 16 / 16 / 0 |
| Epochs | 2 |
| Learning rate | 2e-4, linear schedule, 10 warmup steps, weight decay 0.01 |
| Optimizer | AdamW 8-bit |
| Effective batch size | 8 (2 per device x 4 gradient accumulation) |
| Hardware | one T4 GPU, about 1 hour |

## Prompt used in training

The image is passed alongside this text instruction:
```
Extract the receipt in the image into JSON with exactly these keys:
{"items": [{"name": str, "qty": str or null, "price": number or null}], "subtotal": number or null, "tax": number or null, "total": number or null}
Rules: prices as plain numbers in the receipt's currency (60.000 means 60000); use null when a field is not on the receipt; copy item names as written. Return only the JSON.
```
Resize images so the longest side is at most 1,024 px, and use greedy decoding.

## Usage
```python
from unsloth import FastVisionModel
model, tokenizer = FastVisionModel.from_pretrained("chandranarvind/qwen3-vl-2b-receipt-extractor", load_in_4bit=True)
FastVisionModel.for_inference(model)

msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VPROMPT}]}]
prompt = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
inputs = tokenizer(image, prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=512, do_sample=False, use_cache=True)
print(tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```
`VPROMPT` is the instruction above; `image` is a PIL image resized as described.

## Intended use

- Receipt extraction straight from photos or scans, where removing the OCR stage matters more than the last few points of accuracy.
- A baseline for comparing an image-only pipeline with an OCR-plus-text-model pipeline on your own documents.

## Limitations

- Indonesian restaurant receipts only (CORD v2, rupiah); other countries, currencies and layouts are untested.
- Struggles with payment lines (cash, change, rounding) and very long receipts.
- Slower than a text model: 3.09 s per receipt on a T4.
- About 3% of CORD's own labels look wrong, so scores near 1.0 hit a label-noise ceiling.
- 100-receipt test set: differences under ~3 points are within noise.

## Links

- GitHub: [chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)
- Dataset: [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC-BY-4.0)

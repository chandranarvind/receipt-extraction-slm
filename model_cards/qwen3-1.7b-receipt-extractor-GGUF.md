---
license: apache-2.0
base_model: chandranarvind/qwen3-1.7b-receipt-extractor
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
- gguf
- ollama
- llama-cpp
- quantized
- on-device
- structured-output
- qwen3
---

![Receipt extraction at a glance](https://raw.githubusercontent.com/chandranarvind/receipt-extraction-slm/main/figures/at-a-glance.svg)

**Runs privately on a laptop: this 1.1 GB 4-bit build reads a receipt in about 1.3 s on a MacBook and scores 0.91, so receipt data never has to leave the device. 900+ downloads.**

---

# Qwen3-1.7B receipt extractor: GGUF for laptops (Ollama / llama.cpp)

Quantized GGUF builds of [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor), a Qwen3-1.7B fine-tune that turns receipt text into structured JSON (line items, subtotal, tax, total). The recommended **Q4_K_M** file is 1.11 GB, runs offline on a MacBook at about 1.3 s per receipt, and scores **0.91** total accuracy on 100 held-out CORD v2 receipts.

- **Code and on-device benchmark script:** [github.com/chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)
- **Related models:** [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor) (GPU adapter, 0.97), [qwen3-1.7b-receipt-distilled-haiku](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-distilled-haiku), [qwen3-vl-2b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-vl-2b-receipt-extractor)

## Goal

Make the receipt extractor run privately on commodity hardware with no GPU and no external API, and measure the accuracy of the exact artifact that ships rather than assuming it matches the training-time score.

## Which file to use

Benchmarked on an Apple Silicon MacBook Pro with Ollama, on the same 100 CORD v2 test receipts used for every other model in this project.

| File | Size | Total | Subtotal | Tax | Item-name F1 | Valid JSON | s/receipt | tokens/s | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen3-1.7B.Q8_0.gguf` | 1.83 GB | 0.90 | 0.93 | 0.97 | 0.852 | 100% | 1.84 | 65 | Works; no gain over Q4_K_M |
| **`Qwen3-1.7B.Q4_K_M.gguf`** | **1.11 GB** | **0.91** | **0.92** | **0.97** | 0.832 | **100%** | **1.28** | **96** | **Recommended** |
| `Qwen3-1.7B.Q2_K.gguf` | 0.78 GB | 0.00 | 0.00 | 0.00 | 0.000 | 0% | 5.23 | 101 | **Unusable**: 0/100 valid JSON, 12 endless loops |

**Recommendation: use Q4_K_M.** It scores about the same as Q8_0 (0.91 vs 0.90, well within noise on 100 receipts) while being about 40% smaller (1.11 vs 1.83 GB) and about 30% faster per receipt. Q2_K is unusable: at 2 bits the 1.7B model cannot produce valid JSON, and it is the slowest file because its loops run to the token limit.

## Known gap versus the GPU adapter

Both usable GGUF builds score below the original adapter, which reached **0.97** total accuracy on a GPU with the same test set and prompt:

| Artifact | Total | Item-name F1 |
|---|---|---|
| LoRA adapter on GPU ([qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor)) | 0.97 | 0.869 |
| Q8_0 GGUF on MacBook | 0.90 | 0.852 |
| Q4_K_M GGUF on MacBook | 0.91 | 0.832 |

Because Q8_0 and Q4_K_M score the same, the drop is not caused by 4-bit quantization. Sending the exact training prompt format (bypassing Ollama's chat template) gave the same result (Q4_K_M 0.91), which rules out the prompt wrapper. The likely cause is the export path: the adapter was trained on a 4-bit base (QLoRA) and then merged into 16-bit weights for export, so the merged weights differ from what the adapter was trained against. Candidate fixes are to merge into the dequantized 4-bit base weights, or to train on a 16-bit base (plain LoRA), and then re-score. Until then, treat 0.91 as the deployed accuracy, and re-score whatever build you deploy on your own data.

## Run it

**Ollama:**
```
ollama run hf.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF:Q4_K_M
```
Send the prompt below with thinking off (`"think": false`) and temperature 0. The benchmark used the Ollama chat API with options `{"temperature": 0, "num_ctx": 4096, "num_predict": 512}`. The `Modelfile` in this repo uses Q4_K_M with temperature 0.

**llama-cpp-python** (the exact training format, with thinking disabled):
```python
from llama_cpp import Llama
llm = Llama.from_pretrained(repo_id="chandranarvind/qwen3-1.7b-receipt-extractor-GGUF", filename="*Q4_K_M.gguf", n_ctx=4096, verbose=False)
TEMPLATE = '<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
out = llm(TEMPLATE.replace('{p}', PROMPT.replace('{text}', receipt_text)), max_tokens=512, temperature=0, stop=['<|im_end|>'])
print(out['choices'][0]['text'])
```
`PROMPT` is the training prompt below.

## Prompt used in training (use it exactly)
```
Extract the receipt below into JSON with exactly these keys:
{"items": [{"name": str, "qty": str or null, "price": number or null}], "subtotal": number or null, "tax": number or null, "total": number or null}
Rules: prices as plain numbers in the receipt's currency (60.000 means 60000); use null when a field is not on the receipt; copy item names as written. Return only the JSON.

Receipt:
{text}
```
Use the chat template with thinking off (`enable_thinking=False`) and greedy decoding.

## How it was built

The LoRA adapter from [qwen3-1.7b-receipt-extractor](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor) (QLoRA on `unsloth/Qwen3-1.7B`, rank 16, 2 epochs, 800 CORD v2 receipts) was merged into the base model and exported to GGUF at three quantization levels (Q8_0, Q4_K_M, Q2_K). Each file was then scored on all 100 test receipts on the target laptop, with a resumable benchmark script that is in the GitHub repo.

## Intended use

- Offline, on-device receipt extraction from OCR text, where data must stay on the machine.
- A starting point for local deployment; re-score on your own receipts before relying on it.

## Limitations

- Trained and tested on **Indonesian restaurant receipts** (CORD v2, rupiah). Other countries, currencies and layouts are untested.
- Scores 0.91 on total accuracy, 6 points below the GPU adapter (see the known gap above).
- Most remaining errors are **payment lines**: the cash paid or change given read as the total.
- About 3% of CORD's own labels look wrong (27 of 800 training totals disagreed with a strong teacher model), so scores near 1.0 hit a label-noise ceiling.
- Scored on 100 receipts: each receipt is 1 percentage point, so differences under ~3 points are within noise.
- Speed figures are from one Apple Silicon MacBook Pro; other hardware will differ.

## Links

- GitHub: [chandranarvind/receipt-extraction-slm](https://github.com/chandranarvind/receipt-extraction-slm)
- Dataset: [naver-clova-ix/cord-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC-BY-4.0)

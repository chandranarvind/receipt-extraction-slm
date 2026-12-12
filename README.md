# Receipt Extraction with a Small Language Model That Beats Frontier LLMs

![Receipt extraction at a glance: a fine-tuned 1.7B model reaches 0.97 total accuracy, above prompted Claude at 0.91](figures/at-a-glance.svg)

**In plain English:** a small AI model reads a receipt and returns the totals as clean, structured data.

**Why it matters**
- **Beats prompting a large model:** 0.97 total accuracy vs 0.91 for prompted Claude Haiku 5.5 and Sonnet 5.5, on 100 held-out receipts.
- **Private:** a 1.1 GB laptop build reads a receipt in about 1.3 s (0.91 on a MacBook), so data stays on the device.
- **No human labels needed:** a student trained only on Claude-generated labels scored 0.95.

---


A 1.7B-parameter model, fine-tuned for one job, extracts receipts into structured JSON **more accurately than prompted Claude Haiku 5.5 and Claude Sonnet 5.5** (0.97 vs 0.91 total accuracy on 100 held-out receipts), and its 4-bit build runs offline on a laptop at 1.28 s per receipt (scoring 0.91 after export; see Limitations).

![Total-amount accuracy on 100 held-out receipts](figures/scoreboard.png)

## The goal, and why

Structured extraction from documents (receipts, invoices, forms) is one of the most common enterprise LLM workloads. It is narrow, repetitive and high volume. Sending every document to a frontier model creates three production problems: customer financial data leaves your environment, latency depends on an external API, and the model can change underneath you without notice.

The goal was to test whether a **small, specialised model** could match or beat a frontier LLM on receipt extraction while running privately on commodity hardware, and to prove it with numbers that hold up.

| Input | Output | Why this task |
|---|---|---|
| Receipt text (or photo) | JSON: line items (name, qty, price), subtotal, tax, total | Representative of document extraction, and accuracy is verifiable field by field |

**Success criteria, set before any training:**
1. Beat the frontier models' total accuracy on a frozen test set.
2. Under 2B parameters.
3. Runs locally on a laptop.
4. Every claim re-measured on the exact artifact that ships.

## Workflow

```mermaid
flowchart LR
    A[Define success<br/>frozen gold set + scorer] --> B[Baselines<br/>untrained SLM, Haiku, Sonnet]
    B --> C[Fine-tune<br/>LoRA SFT, Qwen3-1.7B]
    C --> D[Ablations<br/>data size, rank, epochs, base model]
    D --> E[Distillation<br/>train on Haiku labels only]
    D --> F[Vision<br/>photo to JSON, Qwen3-VL-2B]
    E --> G[Stress-test<br/>8B teacher, GKD, GRPO]
    F --> G
    G --> H[Deploy<br/>GGUF Q8/Q4/Q2, re-score on a laptop]
    H --> I[Publish<br/>models + model cards]
```

| Stage | What was done | Outcome |
|---|---|---|
| **1. Define success** | Froze a 100-receipt gold set from the CORD v2 test split; wrote a field-level scorer and validated it against perfect and corrupted answer keys | One measuring stick for every model and decision |
| **2. Baselines** | Scored an untrained Qwen3-1.7B, Claude Haiku 5.5 and Claude Sonnet 5.5 with the same prompt | Bar to beat: **0.91** total accuracy (Haiku and Sonnet tied) |
| **3. Fine-tune** | LoRA SFT of Qwen3-1.7B on 800 CORD v2 receipts, loss on the answer only | **0.97**, beating both frontier models |
| **4. Ablations** | Varied one factor at a time: training examples, LoRA rank, epochs, base model | Data volume moved accuracy 4 points; rank and epochs 1 to 2 |
| **5. Distillation** | Replaced human labels with Haiku-generated labels, same recipe | Student scored **0.95**, above its own teacher (0.91) |
| **6. Vision** | Fine-tuned Qwen3-VL-2B to read receipt photos directly, no OCR | **0.82 to 0.91** on photos |
| **7. Stress-test** | Fine-tuned Qwen3-8B, white-box distillation (GKD), reinforcement learning (GRPO) | None beat plain SFT; root causes diagnosed |
| **8. Deploy** | Exported to GGUF at 8, 4 and 2 bits; benchmarked on a MacBook with Ollama | 4-bit: **1.11 GB, 1.28 s per receipt, 0.91**; 2-bit unusable |
| **9. Publish** | Released four models with model cards on Hugging Face | GGUF build: about 924 downloads (may include automated pulls) |

## Key design decisions

**Evaluation before training.** The gold set and scorer were frozen first, so no result could be tuned to the test. Every model, including the frontier baselines, was scored by the same code on the same receipts. The scorer handles Indonesian number formats (`60.000` is sixty thousand), which would otherwise silently mark correct answers as wrong.

**Frontier models as the bar, not a strawman.** Haiku and Sonnet received exactly the instructions the small model was later trained on. Sonnet tied Haiku on the headline metric, so Haiku served as both the bar to beat and the distillation teacher.

**LoRA instead of full fine-tuning.** Adapters train about 1% of the weights, fit on a single T4-class GPU, and can be swapped per task on one shared base model, which matches how a team would run several narrow models side by side.

**Distillation to remove the labelling bottleneck.** Real projects rarely start with clean human labels. Training on Haiku's labels tested whether the recipe works when the only label source is a stronger model.

**Vision as an alternative pipeline.** A photo-to-JSON model removes the OCR dependency. It was measured on the same gold set so the trade-off is explicit.

**Trying harder methods before declaring a winner.** A larger model, GKD and GRPO were run to confirm plain SFT was not leaving accuracy on the table.

**Re-scoring the shipped artifact.** The GGUF build was benchmarked on the target hardware rather than assumed to match the training-time score. That surfaced a 6-point drop from the export path, which is documented rather than hidden.

## Results

| Receipt extraction (100 held-out CORD v2 receipts) | Total accuracy | Item-name F1 |
|---|---|---|
| Qwen3-1.7B, untrained | 0.69 | 0.584 |
| Claude Haiku 5.5, prompted | 0.91 | 0.854 |
| Claude Sonnet 5.5, prompted | 0.91 | 0.889 |
| Qwen3-1.7B, distilled from Haiku's labels | 0.95 | 0.844 |
| Qwen3-8B, fine-tuned | 0.96 | 0.873 |
| **Qwen3-1.7B, LoRA SFT on 800 receipts** | **0.97** | **0.869** |
| Same model, 4-bit GGUF on a MacBook (Ollama) | 0.91 | 0.832 |

The fine-tuned 1.7B model also scores 0.97 on subtotal and 0.98 on tax, with 100% valid JSON.

| Ablation (Qwen3-1.7B, one change from the 800 / rank 16 / 2 epoch reference) | Total | Item-name F1 |
|---|---|---|
| 100 training receipts | 0.93 | 0.769 |
| 400 training receipts | 0.95 | 0.834 |
| 800 training receipts (reference) | 0.97 | 0.869 |
| LoRA rank 8 | 0.96 | 0.888 |
| 1 epoch | 0.95 | 0.812 |
| Llama-3.2-1B base | 0.94 | 0.836 |

| Other variants | Total | Item-name F1 | Notes |
|---|---|---|---|
| Qwen3-VL-2B, photo to JSON, untrained | 0.82 | 0.662 | 3.51 s per receipt (T4) |
| Qwen3-VL-2B, photo to JSON, fine-tuned | 0.91 | 0.806 | 3.09 s per receipt (T4); reads pixels, no OCR |
| GKD from the 8B into 1.7B (1 epoch) | 0.95 | 0.796 | Ties 1-epoch SFT |
| SFT + GRPO | 0.97 | 0.867 | Zero reward variance, no learning signal |

| On-device (MacBook Pro, Ollama) | Size | Total | Item-name F1 | s/receipt | tokens/s |
|---|---|---|---|---|---|
| Q8_0 | 1.83 GB | 0.90 | 0.852 | 1.84 | 64.8 |
| **Q4_K_M** | **1.11 GB** | **0.91** | **0.832** | **1.28** | **95.7** |
| Q2_K | 0.78 GB | 0.00 (0/100 valid JSON) | 0.000 | 5.23 | 100.9 |

## What the results show

1. **Small and specialised beats big and general on a narrow task.** A 1.7B fine-tune outscored two frontier models on the task it was built for.
2. **Data volume matters more than hyperparameters.** Going from 100 to 800 receipts gained 4 points; rank and epochs moved 1 to 2.
3. **The remaining errors are mostly label noise and payment lines.** About 3% of CORD's training totals look mislabelled (27 of 800 disagreed with the teacher), and most residual model errors are payment lines: cash tendered or change read as the total.
4. **LLM-generated labels are a viable substitute for human labels** on totals (0.95 vs 0.96 at matched settings), though human labels remain better on item names (0.844 vs 0.888 F1), provided the test set is independently labelled.
5. **Heavier methods need headroom.** The 8B model, GKD and GRPO could not improve on a model already at the label-noise ceiling.
6. **Deployment is part of the evaluation.** 4-bit quantization was safe, 2-bit collapsed, and the export path itself reduced accuracy. Only the shipped artifact's score counts.

## Limitations

- The test set is 100 receipts, so each receipt is 1 point and differences under about 3 points are within noise. The headline gap (0.97 vs 0.91) is outside that band.
- CORD v2 is Indonesian restaurant receipts in rupiah. Other countries, currencies and layouts are untested.
- The text models were evaluated on CORD's clean OCR words. A real OCR step will add errors; the vision model's 0.91 is the fairer end-to-end number.
- The 4-bit GGUF scores 0.91, not 0.97, so the deployed build ties rather than beats the frontier baselines. The likely cause, per the model card, is that the adapter was trained on a 4-bit base (QLoRA) and then merged into 16-bit weights for export; closing the gap means fixing the export path, not retraining.
- Payment lines (cash, change, rounding) remain the dominant failure mode across every model.

## Repo layout

```
notebooks/   Ordered notebooks, one per stage (Colab / Kaggle)
src/         Scorer, on-device benchmark, model-card publisher
demo/        Gradio app that runs the 4-bit GGUF on CPU
results/     Score tables and every model's raw predictions
figures/     Charts used in the docs, and the script that regenerates them
docs/        Technical report and product brief
```

| # | Notebook | What it does |
|---|---|---|
| 01 | `01_gold_set_and_scorer.ipynb` | Gold set and receipt scorer |
| 02 | `02_baselines.ipynb` | Untrained 1.7B vs Haiku vs Sonnet |
| 03 | `03_finetune_lora.ipynb` (Colab), `03b_finetune_lora_kaggle.ipynb` (Kaggle) | LoRA SFT of Qwen3-1.7B on 800 receipts |
| 04 | `04_ablations.ipynb` | Data size, rank, epochs, base model |
| 05 | `05_vision_model.ipynb` | Qwen3-VL-2B: receipt photo to JSON |
| 06 | `06_distillation.ipynb` | Distillation from Haiku's labels |
| 07 | `07_advanced_methods.ipynb` | 8B teacher, GKD, GRPO |
| 08 | `08_gguf_export.ipynb` + `src/benchmark_ondevice.py` | GGUF export and on-device benchmark |
| 09 | `09_model_cards.ipynb` | Model cards and demo assets |

Further reading: [technical report](docs/technical-report.md) (engineering detail) and [product brief](docs/product-brief.md) (business case, decisions, rollout).

## Reproducing

- **GPU notebooks:** Colab or Kaggle with a T4 (notebook 07 needs an L4-class GPU for the 8B model). Add the secrets `HF_TOKEN` and, for notebooks that call Claude (02, 06), `ANTHROPIC_API_KEY`. Keys are never stored in code.
- **Gold set:** run notebook 01; it writes `cord_test_gold.jsonl`. The Kaggle notebooks rebuild the identical set in place.
- **On-device benchmark:** install [Ollama](https://ollama.com), then `python3 src/benchmark_ondevice.py path/to/cord_test_gold.jsonl [--raw] [--only Q4_K_M]`. Standard library only.
- **Model cards:** `pip install huggingface_hub`, `hf auth login`, then `python src/publish_model_cards.py` (or `--dry-run`).
- **Demo:** `pip install gradio llama-cpp-python huggingface_hub`, then `python demo/app.py`.
- **Figures:** `python figures/make_figures.py` (needs matplotlib).

## Models on Hugging Face

Under [chandranarvind](https://huggingface.co/chandranarvind):
- [`qwen3-1.7b-receipt-extractor`](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor): fine-tuned receipt extractor (0.97)
- [`qwen3-1.7b-receipt-extractor-GGUF`](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF): 8- and 4-bit builds for Ollama and llama.cpp (Q4_K_M 0.91)
- [`qwen3-1.7b-receipt-distilled-haiku`](https://huggingface.co/chandranarvind/qwen3-1.7b-receipt-distilled-haiku): student trained only on Haiku's labels (0.95)
- [`qwen3-vl-2b-receipt-extractor`](https://huggingface.co/chandranarvind/qwen3-vl-2b-receipt-extractor): receipt photo to JSON (0.91)

**Run it locally:** `ollama run hf.co/chandranarvind/qwen3-1.7b-receipt-extractor-GGUF:Q4_K_M`, then send the prompt from the model card.

Receipt data: [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC-BY-4.0).

## Related

- [chandranarvind/call-analytics-slm](https://github.com/chandranarvind/call-analytics-slm): the same recipe applied to support-call analytics (8 fields, 0.40 to 0.90 average accuracy).
- [chandranarvind/itinerary-evals](https://github.com/chandranarvind/itinerary-evals): a pre-traffic evaluation loop (code checks plus an LLM judge validated against hand-labelled traces) for a GenAI trip planner.

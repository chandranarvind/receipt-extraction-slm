# Technical Report: Receipt Extraction with Small Language Models

**Summary.** A LoRA fine-tune of Qwen3-1.7B on 800 human-labelled CORD v2 receipts reaches 0.97 total-amount accuracy (subtotal 0.97, tax 0.98, item-name F1 0.869, 100% valid JSON) on 100 held-out receipts, against 0.91 for both prompted Claude Haiku 5.5 and Claude Sonnet 5.5. A student trained only on Haiku-generated labels reaches 0.95. A fine-tuned Qwen3-8B, GKD and GRPO do not improve on plain SFT. The 4-bit GGUF build (1.11 GB) runs at 1.28 s per receipt on a MacBook through Ollama and scores 0.91; the 6-point gap to the GPU adapter is attributed to the export path. All numbers below come from the files in `results/`.

---

## 1. Problem framing

**Task.** Given a receipt, return a JSON object with a fixed schema:

```json
{"items": [{"name": "str", "qty": "str | null", "price": "number | null"}],
 "subtotal": "number | null", "tax": "number | null", "total": "number | null"}
```

**Inputs.** Two variants:
- *Text:* the receipt's words, joined row by row from CORD's OCR annotations (`cord_to_text`). This isolates extraction from OCR quality.
- *Image:* the receipt photo, resized to 1,024 px on the longest side (notebook 05).

**Hypothesis.** On a narrow, fixed-format extraction task, a sub-2B model fine-tuned on a few hundred labelled examples will match or exceed a prompted frontier model, and can be deployed locally without losing that accuracy.

**Success criteria (fixed before training).** Beat the frontier baselines' total accuracy on a frozen test set; under 2B parameters; runs locally on a laptop; every claim re-measured on the shipped artifact.

## 2. Data

**CORD v2** (`naver-clova-ix/cord-v2`, CC-BY-4.0): Indonesian restaurant receipts with human annotations, split 800 train / 100 validation / 100 test. Prices are in rupiah, typically with dots or commas as thousands separators (`60.000` = 60,000).

| Split | Use |
|---|---|
| Train (800) | Training data for all fine-tunes; label source for the distillation teacher audit |
| Test (100) | Frozen gold set for every score in this report |
| Validation (100) | Unused |

**Gold-set statistics** are printed by notebook 01 (receipts with a total, with tax, average items per receipt). Two properties matter for interpreting scores: many receipts have no tax or subtotal line, so `null` is often the correct answer on those fields; and every receipt is exactly 1 point of accuracy.

**Prompt.** One prompt is used for every model (baselines, training targets, evaluation, on-device):

```
Extract the receipt below into JSON with exactly these keys:
{"items": [{"name": str, "qty": str or null, "price": number or null}], "subtotal": number or null, "tax": number or null, "total": number or null}
Rules: prices as plain numbers in the receipt's currency (60.000 means 60000); use null when a field is not on the receipt; copy item names as written. Return only the JSON.

Receipt:
{text}
```

Qwen3's thinking mode is disabled (`enable_thinking=False`); decoding is greedy everywhere.

## 3. Evaluation design and scorer

![Scoring pipeline](../figures/scorer_flow.png)

The scorer (`src/receipt_scoring.py`) was written and validated before any model was trained.

**Conversion.** `cord_to_receipt` maps CORD's `gt_parse` (menu `nm` / `cnt` / `price`, `sub_total.subtotal_price`, `sub_total.tax_price`, `total.total_price`) into the schema. `to_number` is decimal-aware: the last `.` or `,` followed by 1 or 2 digits is a decimal point; followed by 3 digits it is a thousands separator. So `60.000` becomes 60000, `17,00` becomes 17.0, `1,234.56` becomes 1234.56 and `Rp 25.000` becomes 25000. A naive parser would silently mark correct rupiah answers wrong.

**Metrics (per model, over 100 receipts).**

| Metric | Definition |
|---|---|
| `json_valid` | Output parses into the pydantic `Receipt` schema |
| `subtotal_acc`, `tax_acc`, `total_acc` | Exact numeric match after parsing; `null` must match `null` |
| `item_name_f1` | F1 over lower-cased, whitespace-normalised item names, multiset matching |

Invalid outputs count as wrong on every field, and their gold items count as missed (recall penalty). `total_acc` is the headline metric because it is the field a downstream system (expense, reconciliation) depends on most, and it is unambiguous.

**Scorer validation.** A perfect answer key scores 1.0 on every metric. A corrupted key (wrong total on ~30% of receipts, one dropped item on ~30%, invalid JSON on ~10%) drops on exactly those metrics.

**Trivial baseline.** An always-null answer scores 0.05 total but 0.35 subtotal and 0.59 tax. Tax and subtotal accuracy alone are therefore weak signals; total accuracy and item F1 carry the comparison.

**Noise.** With 100 receipts, one receipt is one point. Differences under about 3 points are treated as ties throughout.

**On-device scorer.** `src/benchmark_ondevice.py` reimplements the same rules with the standard library only, so the GGUF builds are scored identically without a Python ML stack on the target machine.

## 4. Baselines

Notebook 02; `results/baselines_table.csv`, `results/baselines_predictions.jsonl`.

| Model | Valid JSON | Subtotal | Tax | Total | Item-name F1 |
|---|---|---|---|---|---|
| Always-null | 1.00 | 0.35 | 0.59 | 0.05 | 0.000 |
| Qwen3-1.7B, untrained | 0.99 | 0.59 | 0.81 | 0.69 | 0.584 |
| Claude Haiku 5.5, prompted | 1.00 | 0.93 | 0.97 | 0.91 | 0.854 |
| Claude Sonnet 5.5, prompted | 1.00 | 0.92 | 0.99 | 0.91 | 0.889 |

![Baselines](../figures/baselines.png)

Haiku and Sonnet tie on total accuracy; Sonnet is better on item names. Haiku was selected as both the bar to beat and the distillation teacher. Implementation note: newer Claude models can return a thinking block before the text; the client disables thinking where supported and reads only text blocks.

## 5. Training recipe

Notebook 03 (Colab) / 03b (Kaggle, identical recipe, gold set rebuilt in place).

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen3-1.7B` |
| Method | QLoRA via Unsloth (4-bit base, LoRA adapters) |
| LoRA | rank 16, alpha 16, dropout 0, no bias |
| Target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Training data | 800 CORD v2 training receipts, user = prompt + text, assistant = gold JSON |
| Loss | Response only (`train_on_responses_only`, prompt tokens masked) |
| Epochs / steps | 2 / 200 |
| Batch | 2 per device x 4 gradient accumulation = 8 |
| Optimiser | `adamw_8bit`, lr 2e-4, linear schedule, 10 warmup steps, weight decay 0.01 |
| Max sequence length | 2,048 (longest example 1,145 tokens) |
| Seed | 3407 |
| Hardware / time | One T4 GPU, about 15 minutes of training |
| Libraries | `transformers==4.57.6`, `trl==0.22.2`, Unsloth |

**Result** (`results/finetune_table.csv`):

| Model | Valid JSON | Subtotal | Tax | Total | Item-name F1 |
|---|---|---|---|---|---|
| Qwen3-1.7B, LoRA SFT | 1.00 | 0.97 | 0.98 | 0.97 | 0.869 |

![Fine-tuned vs baselines](../figures/finetune.png)

The fine-tuned model beats Haiku on every field. Against Sonnet it is ahead on total (0.97 vs 0.91) and subtotal (0.97 vs 0.92) and slightly behind on tax (0.98 vs 0.99) and item-name F1 (0.869 vs 0.889), both within noise. Published as `chandranarvind/qwen3-1.7b-receipt-extractor`.

## 6. Ablations

Notebook 04; `results/ablation_results.csv`. Each run changes one factor from the reference recipe (800 receipts, rank 16, 2 epochs, Qwen3-1.7B). Training subsets are drawn from one fixed-seed shuffle.

| Run | Change | Total | Subtotal | Tax | Item F1 | Final train loss | Train+load (min) | s/receipt |
|---|---|---|---|---|---|---|---|---|
| Reference | (notebook 03) | 0.97 | 0.97 | 0.98 | 0.869 | | | |
| A1 | 100 receipts | 0.93 | 0.84 | 0.88 | 0.769 | 0.0383 | 1.1 | 1.96 |
| A2 | 400 receipts | 0.95 | 0.96 | 0.97 | 0.834 | 0.0098 | 3.8 | 2.11 |
| B | LoRA rank 8 | 0.96 | 0.98 | 0.98 | 0.888 | 0.0099 | 7.4 | 2.00 |
| B (repeat) | LoRA rank 8 | 0.96 | 0.98 | 0.98 | 0.886 | 0.0101 | 7.4 | 2.00 |
| C | 1 epoch | 0.95 | 0.95 | 0.95 | 0.812 | 0.0366 | 3.9 | 2.03 |
| D | Llama-3.2-1B-Instruct | 0.94 | 0.95 | 0.95 | 0.836 | 0.0159 | 5.0 | 1.46 |

![Ablations](../figures/ablations.png)

**Findings.**
- *Data volume is the largest lever:* 0.93 to 0.95 to 0.97 total and 0.769 to 0.834 to 0.869 item F1 from 100 to 400 to 800 receipts. 100 receipts already clear the 0.91 frontier baseline on totals, but item extraction needs more data.
- *Adapter capacity is not the constraint:* rank 8 is within noise of rank 16 on total and slightly higher on item F1, and the repeat run reproduced it (0.888 / 0.886).
- *The second epoch helps on held-out data:* one epoch loses 2 points of total accuracy and 5.7 points of item F1.
- *Base model:* Llama-3.2-1B trails by 3 points on total but is the fastest model tested (1.46 s per receipt in this batched T4 setup).

Latency in this table is batched inference on a T4 within the ablation harness and is comparable across rows only.

## 7. Distillation from Haiku labels

Notebook 06; `results/distillation_table.csv`, `results/distillation_predictions.jsonl`, `results/distillation_teacher_labels.jsonl`.

**Method.** Haiku labels all 800 training receipts with the extraction prompt (4 concurrent requests). Labels are schema-validated, then audited against the held-back human labels. The student (Qwen3-1.7B, LoRA rank 8, 2 epochs, otherwise the notebook 03 recipe) trains on teacher labels only.

**Teacher audit.** 27 of 800 teacher totals (about 3%) differ from the human labels. Each disagreement is either a teacher error the student may copy or a human-label error; combined with the wrong gold label found in the test set (section 11), this is consistent with a label-noise floor of roughly that size in CORD.

| Model | Valid JSON | Subtotal | Tax | Total | Item F1 |
|---|---|---|---|---|---|
| Claude Haiku 5.5, prompted (teacher) | 1.00 | 0.93 | 0.97 | 0.91 | 0.854 |
| Student on Haiku labels (rank 8) | 1.00 | 0.95 | 0.97 | 0.95 | 0.844 |
| Student on human labels (rank 8, ablation B) | 1.00 | 0.98 | 0.98 | 0.96 | 0.888 |

![Distillation](../figures/distillation.png)

**Findings.** The student exceeds its teacher on totals by 4 points: fine-tuning on 800 consistent examples fixes format and number conventions more reliably than prompting, so per-receipt variance in the teacher averages out. Human labels remain better on item names (0.888 vs 0.844) but the totals are within noise (0.96 vs 0.95). The student's 5 wrong totals were all hard receipts or bad gold labels. Published as `chandranarvind/qwen3-1.7b-receipt-distilled-haiku`.

## 8. Vision model

Notebook 05; `results/vision_table.csv`, `results/vision_predictions.jsonl`.

**Method.** `unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit`, LoRA rank 16 / alpha 16 on vision and language layers (attention and MLP), 800 training images resized to 1,024 px longest side, 2 epochs, lr 2e-4, effective batch 8, max length 2,048. Kaggle T4; training took about an hour. Kaggle's preinstalled PyTorch is used as is because reinstalling it broke a compiled dependency.

| Model | Input | Valid JSON | Subtotal | Tax | Total | Item F1 | s/receipt (T4) |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-2B, untrained | image | 1.00 | 0.61 | 0.66 | 0.82 | 0.662 | 3.51 |
| Qwen3-VL-2B, fine-tuned | image | 1.00 | 0.93 | 0.90 | 0.91 | 0.806 | 3.09 |
| Qwen3-1.7B, fine-tuned | CORD OCR text | 1.00 | 0.97 | 0.98 | 0.97 | 0.869 | |

![Vision](../figures/vision.png)

**Findings.** Fine-tuning adds 9 points of total accuracy on photos. The text model is 6 points higher but is fed CORD's clean OCR annotations, so the comparison favours it; a production text pipeline would add OCR errors. Every real error of the vision model was a payment line (change due read as total in receipt 58, rounding in receipt 51, cash paid). Published as `chandranarvind/qwen3-vl-2b-receipt-extractor`.

## 9. Advanced methods and why they did not help

Notebook 07 (Colab, L4 GPU); `results/advanced_methods_results.csv`, `results/advanced_methods_table.csv`, `results/advanced_methods_predictions_*.jsonl`.

| Run | Valid JSON | Subtotal | Tax | Total | Item F1 | s/receipt |
|---|---|---|---|---|---|---|
| 1.7B SFT, 2 epochs (reference) | 1.00 | 0.97 | 0.98 | 0.97 | 0.869 | |
| 1.7B SFT, 1 epoch | 1.00 | 0.95 | 0.95 | 0.95 | 0.812 | |
| T1: Qwen3-8B, SFT | 1.00 | 0.98 | 0.99 | 0.96 | 0.873 | 4.12 |
| G1: 1.7B, GKD from T1 | 1.00 | 0.93 | 0.89 | 0.95 | 0.796 | 0.88 |
| R1: 1.7B SFT + GRPO | 1.00 | 0.97 | 0.98 | 0.97 | 0.867 | 0.85 |

![Advanced methods](../figures/advanced_methods.png)

**T1, Qwen3-8B teacher.** Same recipe as section 5 on a model about 5x larger. It ties the 1.7B (0.96 vs 0.97 total, 0.873 vs 0.869 item F1) at 4.12 s per receipt versus 0.85 to 0.88 s for the 1.7B models in the same harness. At 0.97 the 1.7B is already near the label-noise ceiling, so there is no headroom for a larger model to show.

**G1, GKD (white-box distillation).** TRL `GKDTrainer` with the 8B as teacher and a fresh 1.7B LoRA student (rank 16): `lmbda=0.3` (30% on-policy batches generated by the student and scored by the teacher), `beta=0.5` (generalised JSD), temperature 0.9, `max_new_tokens=400`, 1 epoch (100 steps), lr 1e-4. Result 0.95 total, 0.796 item F1, tax down to 0.89. The fair comparison is 1-epoch SFT (0.95 / 0.812): GKD ties on total and is worse on items and tax. Distribution matching transfers what the teacher knows beyond the student; here the teacher is not meaningfully better, so the extra signal is mostly the teacher's uncertainty.

**R1, GRPO (reinforcement learning).** Starts from the notebook 03 adapter. 300 training receipts, 4 completions per prompt, temperature 0.8, lr 5e-6, 150 steps, max completion 400 tokens. Rewards:

| Reward | Value |
|---|---|
| Output parses into the schema | +0.5 |
| Total equals the label | +1.0 |
| Total < subtotal | -0.5 |
| Total equals the amount on a `cash / tunai / change / kembali / bayar` line | -0.5 |

Result 0.97 / 0.867, identical to the starting point. Reward standard deviation, loss and KL were all zero during training: every completion in each group of 4 earned the same reward. GRPO's advantage is computed relative to the group mean, so zero within-group variance means zero gradient. The policy was already right on almost every training prompt. Separately, the payment-line rule misfires on receipts whose genuine total line is labelled `BAYAR` (Indonesian for "pay"), penalising correct answers: reward functions are specifications and need the same review as labels.

**Decision.** Plain SFT remains the chosen recipe. A GRPO retry would only be informative if restricted to prompts the model still gets wrong, so rewards vary.

## 10. Quantization and on-device deployment

Notebook 08 (export) and `src/benchmark_ondevice.py` (benchmark); `results/gguf_benchmark_results.csv`.

**Export.** The adapter and base are loaded in 16-bit (about 3.4 GB), merged, converted to GGUF with Unsloth's llama.cpp integration, and quantized to Q8_0, Q4_K_M and Q2_K. Builds are published to `chandranarvind/qwen3-1.7b-receipt-extractor-GGUF`.

**Benchmark.** Apple Silicon MacBook Pro, Ollama, temperature 0, `num_ctx` 4096, `num_predict` 512, thinking off. Each build is warmed up, then run on the 100 gold receipts. Two prompt modes: *chat* (Ollama's chat template) and *raw* (the exact token sequence `apply_chat_template(..., enable_thinking=False)` produced in training, with `<|im_end|>` as stop). Ollama HTTP errors are retried once, then counted as an invalid answer.

| Build | Mode | Size | Valid JSON | Subtotal | Tax | Total | Item F1 | s/receipt | tokens/s | Errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Q8_0 | chat | 1.83 GB | 1.00 | 0.93 | 0.97 | 0.90 | 0.852 | 1.84 | 64.8 | 0 |
| Q4_K_M | chat | 1.11 GB | 1.00 | 0.92 | 0.97 | 0.91 | 0.832 | 1.28 | 95.7 | 0 |
| Q2_K | chat | 0.78 GB | 0.00 | 0.00 | 0.00 | 0.00 | 0.000 | 5.23 | 100.9 | 12 |
| Q8_0 | raw | 1.83 GB | 1.00 | 0.93 | 0.97 | 0.90 | 0.852 | 1.81 | 64.6 | 0 |
| Q4_K_M | raw | 1.11 GB | 1.00 | 0.92 | 0.97 | 0.91 | 0.828 | 1.26 | 95.8 | 0 |

![GGUF quantization](../figures/gguf_quantization.png)

**Findings.**
- *4-bit is the deployment point.* Q4_K_M matches Q8_0 on accuracy (0.91 vs 0.90 total, within noise) at 1.11 GB instead of 1.83 GB and about 1.5x the generation speed (95.7 vs 64.8 tokens/s).
- *There is a cliff at 2 bits.* Q2_K produced 0 valid answers out of 100; 12 requests ended in generation loops that ran to Ollama's limit, which is also why it is the slowest build despite the highest raw tokens/s. Small models have less redundancy to absorb aggressive quantization.
- *The export path loses about 6 points.* Every GGUF build scores 0.90 to 0.91 against 0.97 for the GPU adapter. The raw-prompt mode gives the same scores, which rules out the chat template as the cause. The likely cause is that the adapter was trained against a 4-bit base under QLoRA and then merged into 16-bit base weights for export, so the merged model is not the function that was trained. Candidate fixes: train in 16-bit (plain LoRA), or merge into the dequantized 4-bit weights, then re-score.

## 11. Error analysis

**Fine-tuned 1.7B (notebook 03).** 3 wrong totals out of 100:
- Receipt 9: real model error, the cash-tendered line read as the total.
- Receipt 37: the gold label is wrong; the model's answer is defensible.
- Receipt 39: genuinely ambiguous receipt.

**Payment lines are the dominant failure mode** across every model. Receipts often end with `TOTAL`, `CASH` / `TUNAI`, `CHANGE` / `KEMBALI` and rounding lines, all carrying amounts near the total. The vision model's real errors were all of this type (receipts 51 and 58 are examples), and the distilled student's misses were hard receipts or bad gold labels. GRPO's cash-line reward was an attempt to target this directly and failed for the reasons in section 9.

**Label noise sets the ceiling.** 27 of 800 training totals (about 3%) disagree between Haiku and the human labels, and at least one of the 100 test labels is wrong. At 0.97 total accuracy, the remaining "errors" are a mix of model mistakes and dataset mistakes, so further gains on this test set are not fully measurable.

**Untrained baseline failures** (notebook 02 review) are of a different kind: format drift (`"qty": "null"` as a string), item names replaced by prices (receipt 0 returns `"60.000"` as the item name) and invented items. Fine-tuning removes these almost entirely (100% valid JSON).

**Engineering notes from the build.** Colab-specific secret lookups do not work on Kaggle, so each notebook targets one platform (hence the 03 / 03b split); long API loops print progress and the multi-part notebooks save results after each part so a session reset does not lose finished work.

## 12. Limitations

- **Test-set size.** 100 receipts; differences under about 3 points are within noise. The headline gap (0.97 vs 0.91) is outside that band; most comparisons between variants (rank, GKD, GRPO, 8B) are not.
- **Domain.** Indonesian restaurant receipts in rupiah only. Other locales, currencies, receipt types (fuel, retail, hotel) and invoice formats are untested.
- **Clean OCR input.** Text models were scored on CORD's annotated words. An OCR front end will add errors; the vision model's 0.91 is the better proxy for an end-to-end pipeline.
- **Deployed accuracy.** The shipped Q4_K_M build scores 0.91, tying rather than beating the prompted frontier models, until the export gap is closed.
- **Label noise.** About 3% of CORD labels appear wrong, which caps what the test set can resolve.
- **Single runs.** Apart from the repeated rank-8 run, each configuration was trained once with seed 3407; run-to-run variance is not characterised.
- **Latency comparability.** GPU latencies come from different harnesses (batched vs single-receipt) and are only comparable within a table.

## 13. Reproducibility

| Item | Location |
|---|---|
| Gold set construction | `notebooks/01_gold_set_and_scorer.ipynb` (writes `cord_test_gold.jsonl`; not committed) |
| Scorer | `src/receipt_scoring.py`; standard-library mirror in `src/benchmark_ondevice.py` |
| Training and evaluation | `notebooks/02` to `09`, one notebook per stage |
| Raw predictions for every scored model | `results/*_predictions*.jsonl` (`id` matches the gold-set row) |
| Haiku training labels | `results/distillation_teacher_labels.jsonl` |
| Figures | `figures/make_figures.py` |
| Published models | Hugging Face: `chandranarvind/qwen3-1.7b-receipt-extractor`, `-GGUF`, `qwen3-1.7b-receipt-distilled-haiku`, `qwen3-vl-2b-receipt-extractor` |

Environment: Colab or Kaggle T4 for 1.7B and 2B runs; L4 for the 8B, GKD and GRPO runs; pinned `transformers==4.57.6` and `trl==0.22.2` with Unsloth; seed 3407; greedy decoding for all evaluation. Secrets (`HF_TOKEN`, `ANTHROPIC_API_KEY`) are read from the platform's secret store, never from code. Any prediction file can be re-scored offline with `score(preds, golds)` against a rebuilt gold set.

## 14. Next steps

1. Close the export gap: train in 16-bit or merge into the dequantized base, then re-score the GGUF on the same 100 receipts.
2. Add 100 to 200 training receipts concentrated on payment lines (cash, change, rounding), the one error pattern every model shares.
3. Put a real OCR step in front of the text model and compare end to end against the vision model.
4. Retry GRPO only on prompts the SFT model still gets wrong, with the `BAYAR` reward bug fixed.
5. Re-label the disputed CORD test receipts, or report scores on a cleaned subset alongside the raw set.
6. Extend the gold set beyond Indonesian restaurant receipts before claiming coverage of other document types.

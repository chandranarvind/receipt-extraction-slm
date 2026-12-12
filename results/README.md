# Results

Summary tables and every model's raw prediction for each test example. All receipt scores are measured on the same 100 held-out CORD v2 test receipts with `src/receipt_scoring.py` (or its standard-library mirror in `src/benchmark_ondevice.py`).

| File | Notebook | Contents |
|---|---|---|
| `baselines_table.csv`, `baselines_predictions.jsonl` | 02 | Always-null, untrained Qwen3-1.7B, prompted Claude Haiku 5.5 and Sonnet 5.5: scores and raw outputs |
| `finetune_table.csv`, `finetune_predictions.jsonl` | 03 | LoRA SFT Qwen3-1.7B on 800 receipts (0.97 total), with the baselines for reference |
| `ablation_results.csv` | 04 | Data size (100, 400), LoRA rank 8 (run twice), 1 epoch, Llama-3.2-1B; includes final training loss, train+load minutes and seconds per receipt |
| `vision_table.csv`, `vision_predictions.jsonl` | 05 | Qwen3-VL-2B photo to JSON, untrained and fine-tuned |
| `distillation_table.csv`, `distillation_predictions.jsonl` | 06 | Student trained on Claude Haiku labels vs the same recipe on human labels |
| `distillation_teacher_labels.jsonl` | 06 | Haiku's labels for the 800 training receipts (receipt text plus teacher JSON) |
| `advanced_methods_results.csv`, `advanced_methods_table.csv` | 07 | Fine-tuned Qwen3-8B (T1), GKD into 1.7B (G1), SFT + GRPO (R1), with SFT and distillation references |
| `advanced_methods_predictions_*.jsonl` | 07 | Raw predictions for T1, G1 and R1 |
| `gguf_benchmark_results.csv` | 08 + `src/benchmark_ondevice.py` | GGUF Q8_0 / Q4_K_M / Q2_K on a MacBook Pro via Ollama, in chat-template and raw-prompt modes |

Column meanings: `json_valid` share of outputs that parse into the schema; `subtotal_acc`, `tax_acc`, `total_acc` exact-match accuracy; `item_name_f1` F1 over normalised item names; `sec_per_receipt` wall-clock inference time per receipt (T4 GPU unless stated; MacBook for the GGUF rows).

The gold set itself (`cord_test_gold.jsonl`) is not committed; notebook 01 rebuilds it from the public CORD v2 test split.

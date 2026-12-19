# Pasqualina — Minimal-Edit American English Style & GEC SLM

Reproducible research codebase, training recipes, evaluation harness, and 9-model Pareto benchmark for training a 4B Small Language Model (`Qwen/Qwen3-4B-Instruct-2507`, Apache-2.0) to convert non-native English—explicitly including Brazilian Portuguese-to-English calques—into natural, idiomatic American English with minimal edits and `< 5%` Clean False Positive Rate (FPR).

## Key Results (NVIDIA L4, ERRANT 3.0.2, 1,000-Rep Cluster Bootstrap)

| Model | CoNLL-14 (AmE) $F_{0.5}$ | W&I Dev (AmE) $F_{0.5}$ | FCE PT-L1 (AmE) $F_{0.5}$ | PT-EN Calque $F_{0.5}$ | Clean AmE FPR ↓ | Batch-1 P50 / P95 (ms) | Batched $/1M Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-Shot Qwen3-4B | 26.70 | 25.62 | 25.42 | 37.34 | 65.00% | 834 / 1,496 | $0.0300 |
| Zero-Shot Qwen3-30B-A3B | 32.83 | 30.32 | 30.78 | 44.37 | 63.25% | 322 / 545 | $0.0375 |
| Zero-Shot Qwen3-14B-FP8 | 43.54 | 37.87 | 41.23 | 53.69 | 50.75% | 1,544 / 2,734 | $0.1486 |
| Track A: SFT LoRA (4B) | 55.49 | 51.50 | 55.51 | 89.20 | 6.58% | 870 / 1,503 | $0.0489 |
| Track B1: Off-Policy DPO+SFT | 55.24 | 50.74 | 55.15 | 88.93 | 8.08% | 869 / 1,530 | $0.0483 |
| **Track B2: On-Policy DPO+SFT** | **57.83** | 51.71 | 57.24 | **91.78** | **3.58%** (`0.00%` WikiText) | 870 / 1,503 | **$0.0483** |
| Track C: Gate(0.21)+B2 (70% clean) | 57.81 | **51.74** | **57.33** | 91.23 | 3.25% | 424 / 1,420 | $0.0309 |
| **Track C: Gate(0.50)+B2 (70% clean)** | 57.37 | 51.00 | 57.30 | 90.09 | **2.08%** | **19.5** / 1,253 | **$0.0198** |

See [reports/final/Pasqualina_Final_Report.md](reports/final/Pasqualina_Final_Report.md) for the complete analysis, 43-edit clean FPR audit, 25-example Failure Mode Taxonomy, and B2B commercialization roadmap.

## Repository Structure

- `configs/project.yaml` — Unified dataset, synthesis, filtering, training, and evaluation configuration.
- `src/pasqualina/` — Core library: prompts, BrE/AmE dialect detector, alignment-preserving ERRANT retokenizer, M2 parser, 18-category PT-EN calque taxonomy, filtering utilities, and ERRANT/Wilson/bootstrap/economics metrics.
- `scripts/01_prepare_corpora.py` — Downloads/parses W&I+LOCNESS, FCE, CoNLL-2014, and clean AmE sources; applies BrE filtering and 13-gram decontamination; freezes all evaluation suites.
- `scripts/02_teacher_pilot.py` — 200-example open-weight teacher pilot on Colab GPU.
- `scripts/03_synthesize_data.py` — 5-stream synthetic PT-EN calque & length-bias-hardened negative generator (80+ calque patterns).
- `scripts/04_filter_dataset.py` — Calibrated GPU filtering (`BAAI/bge-small-en-v1.5`, bidirectional `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, RapidFuzz Levenshtein, MinHash dedup).
- `scripts/05_train_track_a_sft.py` — Track A LoRA SFT (`trl==1.20.0`, `LengthBucketSampler`).
- `scripts/06_train_track_b_dpo.py` — Track B multi-loss DPO+SFT (`loss_type=["sigmoid", "sft"]`).
- `scripts/06b_mine_onpolicy_dpo.py` — Leak-free on-policy preference mining from Track A greedy clean FPs and dirty over-edits.
- `scripts/07_train_track_c_gate.py` & `scripts/07b_recalibrate_gate.py` — `answerdotai/ModernBERT-base` binary gate + split conformal risk control (`alpha=0.04`).
- `scripts/08_run_inference_and_latency.py` & `scripts/08b_score_nli_and_gate_gpu.py` — vLLM inference, pinned 500-req batch-1 latency benchmark, Track C gating, and GPU bidirectional NLI scoring.
- `scripts/09_evaluate_all.py` — Full 5-metric ERRANT 3.0.2 evaluation harness, failure extraction, and figure generation (`--replot_only` regenerates plots from `pareto_metrics.json`).
- `reports/final/` — `Pasqualina_Final_Report.md`, `pareto_metrics.json`, `failure_taxonomy.json`, and 3 publication figures.

## Quick Replot / Local Evaluation

```bash
PYTHONPATH=src .venv/bin/python scripts/09_evaluate_all.py --out_dir reports/final --replot_only
```

## License & Data Governance

Code in this repository is Apache-2.0. The trained research weights (`models/`) used W&I+LOCNESS and FCE under a research-only track and are **not** licensed for commercial redistribution; swap W&I+LOCNESS/FCE for C4-200M (CC BY 4.0) before commercial deployment.

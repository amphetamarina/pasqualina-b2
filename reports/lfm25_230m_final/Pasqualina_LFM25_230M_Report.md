# Pasqualina LFM2.5-230M Research Report

Date: December 19, 2026

Base model: [`LiquidAI/LFM2.5-230M`](https://huggingface.co/LiquidAI/LFM2.5-230M) (`Lfm2ForCausalLM`, 229,693,184 params, hybrid 8 double-gated short-conv + 6 GQA blocks)

4B reference model: [`marinarosa/pasqualina-b2-4b`](https://huggingface.co/marinarosa/pasqualina-b2-4b)

## 1. Summary

This study adapts the winning Pasqualina pipeline (**Track A full-FT SFT → on-policy mistake mining → Track B2 full-FT DPO+SFT**) to `LiquidAI/LFM2.5-230M`—**17× smaller** than `Qwen3-4B-Instruct-2507`—on an NVIDIA L4 (24 GB). Track B1 (offline teacher DPO) and Track C (ModernBERT-base 149M gate) were intentionally skipped.

The winning 230M checkpoint is **`b2_230m_w05_lr2e6`** (full-FT Track A `lr=5e-5`, 2 epochs → on-policy mining → full-FT Track B2 `loss_type=[sigmoid, sft]`, `loss_weights=[1.0, 0.5]`, `beta=0.2`, `lr=2e-6`, 1 epoch).

Compared with `pasqualina-b2-4b` on the exact same frozen American English evaluation slices:
- **PT-EN calques:** **89.34 F0.5** (`[85.53, 93.21]`) vs. **91.78** (`[87.67, 95.24]`) on 4B — beats 4B SFT (`89.20`) with overlapping 95% CIs.
- **CoNLL-14:** **52.36 F0.5** (`[49.19, 55.42]`, **P=64.1% / R=30.2%**) vs. **57.83** (`[55.11, 60.56]`, P=63.6% / R=42.5%) — higher precision than 4B.
- **Clean FPR:** **4.83%** (58/1,200, Wilson CI `[3.76%, 6.20%]`) vs. 3.58% on 4B.
- **LOCNESS zero-edit FPR:** **13.26%** — lower than 4B (`14.11%`).
- **NLI contradiction >0.5 (CoNLL-14):** **0.53%** — lower than 4B (`0.61%`).
- **Latency & cost (vLLM 0.35.0, NVIDIA L4):** **83.3 ms P50 / 136.7 ms P95** (**10.4× faster P50, 11.0× faster P95**), **30,568 batched tok/s** (**6.8× higher throughput**), **\$0.0071 / 1M tokens** (**6.8× cheaper** than 4B's \$0.0483).

## 2. Main Results (AmE-Compatible Slices)

| Model | CoNLL-14 F0.5 (P / R) | W&I Dev F0.5 | FCE PT-L1 F0.5 | PT-EN Calque F0.5 | Clean FPR | LOCNESS 0-edit FPR | NLI >0.5 | P50 / P95 (L4) | Batched tok/s | \$ / 1M tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zero_shot_4b` | 26.70 (24.1 / 47.1) | 25.62 | 25.42 | 37.34 | 65.00% | 78.11% | 0.53% | 834.3 / 1,496.2 ms | 7,272 | \$0.0300 |
| `track_a_sft_4b` | 55.49 (58.0 / 47.3) | 51.50 | 55.51 | 89.20 | 6.58% | 20.42% | 0.69% | 870.5 / 1,502.6 ms | 4,466 | \$0.0489 |
| `track_b2_onpolicy_dpo_4b` | **57.83** (63.6 / 42.5) | **51.71** | **57.24** | **91.78** | 3.58% | 14.11% | 0.61% | 869.5 / 1,502.9 ms | 4,520 | \$0.0483 |
| `zero_shot_230m` | 29.54 (43.9 / 12.8) | 20.15 | 20.31 | 36.59 | 6.67% | 19.58% | 0.53% | 79.1 / 132.4 ms | 40,801 | \$0.0053 |
| `track_a_sft_230m` (`lr=2e-5`) | 50.65 (57.1 / 34.8) | 41.85 | 43.97 | 82.49 | 7.50% | 22.11% | 0.46% | 80.4 / 131.2 ms | 31,688 | \$0.0069 |
| `track_a_sft_230m_lr5e5` (`lr=5e-5`) | 51.17 (59.2 / 33.2) | 42.30 | 48.46 | 86.03 | 6.50% | 16.84% | 0.61% | 83.5 / 136.6 ms | 31,601 | \$0.0069 |
| `b2_230m_sft1_lr1e6` (`w=[1.0,1.0], lr=1e-6`) | 51.62 (60.4 / 32.7) | 42.34 | 48.87 | 87.98 | 6.08% | 15.37% | 0.53% | 82.0 / 135.2 ms | 31,599 | \$0.0069 |
| **`b2_230m_w05_lr2e6` (`w=[1.0,0.5], lr=2e-6`)** | **52.36 (64.1 / 30.2)** | **42.48** | **48.71** | **89.34** | **4.83%** | **13.26%** | **0.53%** | **83.3 / 136.7 ms** | **30,568** | **\$0.0071** |
| `b2_230m_w025_lr15e6` (`w=[1.0,0.25], lr=1.5e-6`) | 52.19 (62.1 / 31.8) | **42.52** | **49.52** | 88.66 | 5.42% | 14.32% | 0.53% | 83.4 / 137.0 ms | 31,596 | \$0.0069 |
| `track_b2_onpolicy_dpo_230m` (base `2e-5`, ultra-safe) | 47.52 (65.8 / 22.5) | 39.76 | 48.64 | 87.73 | **3.17%** | **7.58%** | **0.15%** | 81.5 / 135.0 ms | 31,300 | \$0.0070 |

Full metrics, confidence intervals, and per-source breakdowns are in `pareto_metrics.json`. Figures are in `figures/`.

## 3. Data & Ablation Notes

- **Path A (research-only):** Rebuilt with `PASQ_EXTENDED_CALQUES=1` (`113` additional non-overlapping phrase-level PT-EN backward rules curated from earlier PT-EN mistake examples; frozen `pt_en_calque_test` left untouched).
  - Backward rule calques: **2,233** (vs. 1,695 in 4B, +32%).
  - `sft_train.jsonl`: **32,000** pairs (exact 25% clean identity; 4,623 forward calques, 2,619 backward LLM, 1,968 backward rule).
  - `dpo_train.jsonl` pool: **22,117** triplets (exact 25% clean; 62.1% longer, 23.7% same-length, 14.2% shorter).
  - Decontaminated against **116,904** eval 13-grams.
- **Full-FT vs. LoRA:** At 230M params (~460 MB BF16), full fine-tuning ran comfortably on L4 (`8.36 GB` peak VRAM for SFT in **~6 min**, `5.14 GB` peak VRAM for DPO with `precompute_ref_log_probs=True` in **~3.5 min**).
- **Key hyperparameter finding:** The original 4B DPO recipe (`w=[1.0, 0.25], lr=2e-6`) on `lr=2e-5` Track A pushed reward margin to `4.05` (`99.9%` acc) and collapsed CoNLL-14 recall (`34.8% → 22.5%`). Raising Track A LR to **`5e-5`** (`eval_loss` `0.1304 → 0.1218`) and strengthening the SFT anchor to **`w=[1.0, 0.5]`** recovered recall while still lowering Clean FPR (`6.50% → 4.83%`), LOCNESS FPR (`16.84% → 13.26%`), and raising PT-EN calque F0.5 (`86.03 → 89.34`).
- **Edit minimalism (`b2_230m_w05_lr2e6`):** Mean token Levenshtein distance on PT-EN calque edits is **1.42** (median **1.0**), vs. **1.36** gold (`ratio_to_gold=0.992` across all 190 items).

## 4. Environment & Versions

- GPU: NVIDIA L4 (23,034 MiB); **7.15 Colab compute units total** (`3,020.36 → 3,013.21`), covering full corpus rebuild, 30B synthesis + filtering, smoke test, 3 SFT runs, 2 on-policy mining passes, 7 DPO runs, 10 vLLM evals, NLI scoring, and `n_bootstrap=1000` Pareto evaluation.
- Stack: `torch 2.14.0+cu130`, `transformers 5.24.1`, `trl 1.20.0`, `peft 0.22.0`, `accelerate 1.16.0`, `vllm 0.35.0`, `errant 3.0.2`, `spacy 3.8.21`.
- Verified special tokens: `bos='<|startoftext|>'(1)`, `eos='<|im_end|>'(7)`, `pad='<|pad|>'(0)`. Both right-padding and left-padding forward passes passed finite-loss checks on `Lfm2ForCausalLM`.

## 5. License & Limitations

- **Research-only weights:** Training used W&I+LOCNESS and FCE (non-commercial research licenses).
- **Base model license:** `LiquidAI/LFM2.5-230M` uses **LFM Open License v1.0** (free for research and commercial entities under \$10M USD annual revenue).
- **Known limits:** Lower recall on complex multi-error learner essays (CoNLL-14 R=30.2%, W&I F0.5=42.48 vs. 4B's 51.71). Some legitimate `actually` uses still trigger `actually → currently` (`failure_taxonomy.json`). Do not auto-apply edits without human review.

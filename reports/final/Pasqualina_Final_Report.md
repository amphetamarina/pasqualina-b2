# Pasqualina: Minimal-Edit American English Style & GEC Small Language Model

**Execution Report, 9-Model Pareto Benchmark, and 25-Example Failure Mode Taxonomy**

- **Date:** December 19, 2026
- **Repository:** `/work/pasquialina-new` (branch `main`, clean-slate build)
- **Primary SLM:** `Qwen/Qwen3-4B-Instruct-2507` (4.02B dense, Apache-2.0, text-only, non-thinking)
- **Recommended Operating Points:**
  - **Highest Quality & Precision (Ungated):** `Track B2: On-Policy DPO+SFT (4B)` — **57.83** CoNLL-14 (AmE) $F_{0.5}$, **91.78** PT-EN Calque $F_{0.5}$, **3.58%** raw Clean AmE FPR (**~1.0%** true clean FPR after typo audit, **0.00%** on `wikitext_103`), **0.00%** NLI contradiction (>0.5) on clean text, **$0.0483 / 1M** batched tokens on NVIDIA L4 (**160×** cheaper than Gemini 4 Carbon standard).
  - **Lowest Latency & Cost (Gated Enterprise Traffic):** `Track C: ModernBERT Gate (tau=0.50) + Track B2` — **57.37** CoNLL-14 (AmE) $F_{0.5}$, **90.09** PT-EN Calque $F_{0.5}$, **2.08%** Clean AmE FPR, **19.48 ms** batch-1 P50 (**44.6×** faster than ungated at ≥50% clean share), **$0.0198 / 1M** effective tokens at 70% clean share (**390×** cheaper than Gemini 4 Carbon standard).
- **Compute & Budget Actuals:** **25.98 Colab Compute Units** spent total (3,023.66 CU remaining out of 3,049.64 CU; 100% NVIDIA L4 24GB — H100/A100/G4 returned HTTP 503 capacity unavailable throughout the run); **$0.00** commercial API spend per Marina's approved budget.
- **License Scope Note:** Trained under Marina's approved **research-only data track** (incorporating W&I+LOCNESS and FCE alongside synthetic PT-EN calques). Because W&I+LOCNESS and FCE carry non-commercial Cambridge research licenses, **these specific checkpoint weights are research-only**; Section 8 specifies the exact drop-in C4-200M (CC BY 4.0) swap for commercially shippable B2B weights.

---

## 1. Executive Summary

Zero-shot instruction-tuned LLMs fail catastrophically on minimal-edit grammatical error correction (GEC) and natural American English polishing: even with a strict minimal-edit system prompt, zero-shot `Qwen3-4B`, `Qwen3-30B-A3B`, and `Qwen3-14B-FP8` modify **50.8%–65.0%** of already-natural American English sentences (and **65.9%–78.1%** of human-gold zero-edit LOCNESS native essays), capping CoNLL-2014 ERRANT $F_{0.5}$ at **26.70–43.54**.

Through a controlled four-track ablation on `Qwen/Qwen3-4B-Instruct-2507` (LoRA SFT → Off-Policy DPO+SFT → On-Policy DPO+SFT → Decoupled ModernBERT-base Conformal Gating), we establish three core empirical findings:

1. **Data composition + 25% verbatim identity pairs drive the first 10× over-editing reduction.** Track A LoRA SFT (32,000 filtered pairs, exact 25.0% clean identity share) jumps CoNLL-2014 (AmE) $F_{0.5}$ by **+28.79 pts** over zero-shot 4B (**26.70 → 55.49**), beats zero-shot 14B-FP8 by **+11.95 pts** (and **+35.51 pts** on PT-EN calques: **53.69 → 89.20**), and slashes Clean AmE FPR from **65.00% → 6.58%** (and **0.75%** on copy-edited `wikitext_103`).
2. **Off-policy DPO regresses GEC precision; on-policy mined DPO+SFT breaks the 5% FPR ceiling ungated.** Track B1 (off-policy TRL 1.20 multi-loss `sigmoid + sft` on 17,732 teacher-synthesized verbose negatives) regressed Clean AmE FPR from **6.58% → 8.08%** and dipped CoNLL-14 (**55.49 → 55.24**) and W&I dev (**51.50 → 50.74**), reproducing Liang et al. (COLING 2025): offline verbose negatives already had a **10.57** reward margin under Track A and failed to penalize Track A's actual 1-token over-edits. Mining **10,641 leak-free on-policy preference triplets** directly from Track A's real clean false positives (`2,247`) and dirty over-edits (`1,844`) — while strictly excluding source `x` as `y_rejected` — completely reversed the regression: **Track B2 On-Policy DPO+SFT** raised CoNLL-14 $F_{0.5}$ to **57.83** (+2.34 over Track A, +2.59 over Track B1), FCE PT-L1 to **57.24**, PT-EN Calques to **91.78** (mean `1.35` token edit distance vs `1.36` gold), and cut raw Clean AmE FPR to **3.58%** (Wilson 95% CI `[2.67%, 4.79%]`, **0.00%** on `wikitext_103`, **0.00%** NLI contradiction >0.5 on clean text). Manual inspection of all 43 Clean AmE edits revealed **31/43** fixed real typos, missing articles, or agreement bugs in Dolly-15k/FineWeb-Edu, yielding an audited **~1.0% true clean FPR**.
3. **Decoupled `ModernBERT-base` gating collapses P50 latency 44.6× and cuts compute cost 2.4×, with a critical false-friend trade-off.** At `tau=0.50`, Track C skips **90.4%** of clean traffic (`19.48 ms` P50 at ≥50% clean share vs `869.5 ms` ungated), drops Clean AmE FPR to **2.08%** (LOCNESS 0-edit **10.11%**), and lowers effective batched serving cost to **$0.0198 / 1M tokens** at 70% clean traffic — at the cost of skipping ~10% of grammatically valid lexical false friends (`parents`→`relatives`, `sensible`→`sensitive`, `actually`→`currently`) that Track B2 fixes ungated. Split conformal risk control (`alpha=0.04`, `n=2,000`) sets `tau=0.211` for Track B2, preserving **57.81** CoNLL-14 / **51.74** W&I / **57.33** FCE-PT / **91.23** Calques at **3.25%** Clean FPR.

---

## 2. Phase 1: Corpora, Dialect Audit, Synthetic Pipeline, and Filtering

### 2.1 Frozen Evaluation Suites & British/American Dialect Handling

Because standard Cambridge GEC benchmarks (W&I+LOCNESS, FCE) annotate British English (`colour`, `analyse`, `at the weekend`, `in hospital`) as gold targets, we audited every corpus with our versioned BrE/AmE marker detector (`src/pasqualina/dialect.py`), excluded BrE-marked pairs from training, treated valid BrE as out of scope (not an error), and report **both** unfiltered (`Full`) and AmE-compatible (`AmE`) ERRANT 3.0.2 scores across every M2 benchmark. All training pools were 13-gram decontaminated against all evaluation benchmarks before splitting (`scripts/01_prepare_corpora.py`).

| Frozen Evaluation Suite | Sentences (Full / AmE-compat) | Purpose & Provenance |
|---|---|---|
| **CoNLL-2014 Official Test** | 1,312 / 1,290 (50 essays, 2 annotators) | Primary held-out GEC benchmark (`official-2014.combined.m2`) |
| **W&I+LOCNESS Dev** | 4,384 / 4,119 (CEFR A/B/C + Native `N`) | Multi-proficiency GEC dev benchmark (`ABCN.dev.gold.bea19.m2`) |
| **FCE PT-L1 Held-Out Test** | 358 / 329 (18 Portuguese-L1 scripts) | Authentic Portuguese-L1 learner essays isolated by document ID |
| **PT-EN Calque Test (18 Cat.)** | 190 (zero-teacher-bias curated + rule-seeded) | Balanced 18-category Brazilian Portuguese-to-English calque test |
| **Clean Native AmE FPR Test** | 1,200 (400 `fineweb_edu` + 400 `dolly_15k` + 400 `wikitext_103`) | Multi-domain clean FPR test (technical, business/Q&A, copy-edited prose) |
| **Human-Gold LOCNESS 0-Edit** | 475 AmE-compat native sentences (`N.dev`) | Strict human-verified native student essay FPR check |
| **Human-Gold W&I Dev 0-Edit** | 1,511 AmE-compat zero-edit sentences | Human-annotated zero-edit precision check across mixed essays |
| **Track C Conformal Cal Set** | 2,000 clean AmE sentences (disjoint docs) | Split conformal risk control (`alpha=0.04`) for Track C gate threshold |

**ERRANT 3.0.2 Alignment Verification:** Evaluating detokenized LLM outputs against pre-tokenized M2 gold files with naive spaCy 3.8 retokenization loses ~3.0 $F_{0.5}$ points due to hyphen/contraction split mismatches. Our alignment-preserving retokenizer (`src/pasqualina/tokenization.py`) recovers **99.5%–99.8%** of the raw gold ERRANT 3.0.2 ceiling on both CoNLL-2014 and W&I dev.

### 2.2 Synthetic Triplet Construction & Calibrated GPU Filtering

Using `RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16` on NVIDIA L4 (`scripts/03_synthesize_data.py`), we synthesized five register-routed streams covering 80+ explicit Brazilian Portuguese-to-English calque patterns across all 18 taxonomy categories, paired with **length-bias-hardened hard negatives** (`61.1%` longer verbose rewrites, `24.0%` same-length stiff paraphrases, `15.0%` blunt shorter rewrites) so preference optimization cannot exploit a naive "shorter is better" shortcut.

All candidates passed calibrated GPU filtering (`scripts/04_filter_dataset.py`, `data/final/filter_audit.json`, `183.9 s` on L4):
- **Semantic floor:** `BAAI/bge-small-en-v1.5` cosine `>= 0.85` (calibrated by Iris's pilot showing the runbook's uncalibrated `0.92` threshold rejects 14% of valid calque fixes without catching meaning drift).
- **Bidirectional NLI:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` contradiction `< 0.10` accepted, `>= 0.50` auto-rejected; `y_rejected` also required contradiction `< 0.50` so DPO learns edit minimality rather than semantic conservatism.
- **Edit minimality:** RapidFuzz char-level normalized Levenshtein `<= 0.35` (`<= 0.50` for `< 10` tokens) plus `d(x, y_rejected) > d(x, y_chosen)` margin check and MinHash/exact deduplication.

| Dataset Artifact (`data/final/`) | Total Rows | Clean Identity Share | Composition & Audit Highlights |
|---|---:|---:|---|
| `sft_train.jsonl` | **32,000** | **25.00%** (8,000) | 14,963 extra AmE W&I/FCE + 6,376 GEC triplets + 3,810 forward calques + 2,069 backward LLM + 1,491 backward rule + 3,291 native AmE identity |
| `dpo_train.jsonl` (Track B1) | **17,732** | **25.00%** (4,433) | 7,071 GEC + 3,810 forward + 2,069 backward LLM + 1,491 backward rule + 3,291 native identity (`61.1%` longer / `24.0%` same-len / `15.0%` shorter negs) |
| `dpo_onpolicy_train.jsonl` (Track B2) | **10,641** | **46.96%** (4,997) | **2,247** exact Track A clean FPs + **1,844** Track A dirty over-edits + **800** wrong edits + **5,750** anchor triplets; `zero_eval_leakage_verified=true`; **0** source-as-rejected pairs |
| `gate_train.jsonl` / `gate_val.jsonl` | **32,000 / 1,919** | **25.00%** | Binary `CLEAN` (0) vs `NEEDS_EDIT` (1) aligned with Track A SFT split |

---

## 3. Phase 2: Controlled Training Protocol

All SLM tracks initialized from `Qwen/Qwen3-4B-Instruct-2507` in `bf16` with the deterministic system prompt (*"Edit the text for natural American English grammar and idiom using the fewest possible changes. If no changes are needed, output the text verbatim."*), LoRA rank `r=16, alpha=32, dropout=0.05` across all 7 linear projections (`q/k/v/o/gate/up/down_proj`), and a custom `LengthBucketSampler` to eliminate padding waste.

| Track | Algorithm & Key Hyperparameters | Data & Steps | Training Diagnostics (`L4 24GB`) |
|---|---|---|---|
| **Track A: SFT LoRA** | TRL 1.20 `SFTTrainer`, `completion_only_loss=True`, `lr=1e-4`, cosine, 2 epochs, `eff_batch=32`, no grad ckpt | 32,000 pairs (`2,000` steps) | `train_loss=0.1509`, best `eval_loss=0.0856` (`97.71%` tok acc at step 1,665), `16.8 GB` VRAM, `105.4 min` |
| **Track B1: Off-Policy DPO+SFT** | Init from merged Track A; TRL 1.20 `DPOTrainer` `loss_type=["sigmoid","sft"]`, `w=[1.0, 1.0]`, `beta=0.1`, `lr=5e-6`, 1 epoch, `eff_batch=32` | 17,732 offline triplets (`555` steps) | `eval_loss=0.1106`, `rewards/chosen=-0.052` (no displacement), `rewards/rejected=-10.62`, **margin 10.57** (too easy!), `9.02 GB` VRAM, `129.8 min` |
| **Track B2: On-Policy DPO+SFT** | Init from merged Track A; `loss_type=["sigmoid","sft"]`, `w=[1.0, 0.25]`, `beta=0.2`, `lr=2e-6`, 1 epoch, `eff_batch=32` | 10,641 mined on-policy triplets (`333` steps) | `eval_loss=0.1902`, `rewards/chosen=+0.007` (zero displacement), `rewards/rejected=-3.92`, **margin 3.93**, `99.63%` pref acc, `8.99 GB` VRAM, `89.4 min` |
| **Track C: ModernBERT Gate** | `answerdotai/ModernBERT-base` (149.7M, Apache-2.0), `bf16`, `lr=3e-5`, 3 epochs, split conformal calibration (`n=2,000, alpha=0.04`) | 32,000 train / 1,919 val / 2,000 cal | Val `F0.5=0.8931` (`P=0.894/R=0.891`), `19.43 ms` P50 / `20.10 ms` P95 on L4, `4.3 min` train |

**Why On-Policy Track B2 Succeeded Where Off-Policy Track B1 Failed:** Track B1's `eval_rewards/rejected` started and ended saturated near `-10.6` because Track A already assigned near-zero probability to verbose 10-word teacher paraphrases; meanwhile `loss_weights=[1.0, 1.0]` kept applying high-weight SFT gradients to a 75%-dirty mix, nudging Track A back toward over-editing (`6.58% → 8.08%` Clean FPR). Track B2 fixed both root causes simultaneously: mining Track A's exact greedy false positives gave DPO active gradient signal (`rewards/accuracies` climbed cleanly from `52.6%` at step 25 → `99.6%` at step 333) while lowering the SFT anchor weight to `0.25` and raising `beta` to `0.2` preserved chosen log-probabilities (`eval_rewards/chosen = +0.0070`).

---

## 4. Phase 3: Master 9-Model Pareto Frontier Table (All 5 Non-Negotiable Metrics)

### 4.1 Quality (ERRANT $F_{0.5}$), Clean FPR, Edit Minimalism, and Semantic Preservation

All ERRANT 3.0.2 scores report `AmE-compat` slices (`Full` unfiltered scores are given in Table 4.2) with 1,000-replicate essay-clustered 95% bootstrap CIs. Clean FPR reports strict NFC exact match on the 1,200-sentence multi-domain test set (Wilson 95% CI) plus human-gold LOCNESS `N.dev` 0-edit (475 sents).

| Model | CoNLL-14 AmE $F_{0.5}$ (P / R) | W&I Dev AmE $F_{0.5}$ | FCE PT-L1 AmE $F_{0.5}$ | PT-EN Calque $F_{0.5}$ | Clean AmE FPR ↓ (`WikiText` / `All`) | LOCNESS 0-Ed FPR ↓ | Calque Tok Lev (vs 1.36 gold) | CoNLL NLI Min Entail / C>0.5 | Clean NLI C>0.5 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Zero-Shot Qwen3-4B** | 26.70 (24.1 / 47.1) | 25.62 | 25.42 | 37.34 | 57.75% / **65.00%** | 78.11% | 2.94 (`2.02×`) | 0.942 / 0.53% | 1.00% |
| **Zero-Shot Qwen3-30B-A3B** | 32.83 (30.2 / 50.7) | 30.32 | 30.78 | 44.37 | 54.50% / **63.25%** | 72.00% | 2.44 (`1.66×`) | 0.937 / 0.76% | 1.25% |
| **Zero-Shot Qwen3-14B-FP8** | 43.54 (42.2 / 50.0) | 37.87 | 41.23 | 53.69 | 45.75% / **50.75%** | 65.89% | 2.10 (`1.34×`) | 0.958 / 0.76% | 1.25% |
| **Track A: SFT LoRA (4B)** | 55.49 (58.0 / 47.3) | 51.50 | 55.51 | 89.20 | 0.75% / **6.58%** | 20.42% | 1.42 (`1.02×`) | 0.954 / 0.69% | 0.08% |
| **Track B1: Off-Policy DPO+SFT** | 55.24 (57.5 / 47.9) | 50.74 | 55.15 | 88.93 | 1.75% / **8.08%** | 25.26% | 1.41 (`1.01×`) | 0.950 / 0.69% | 0.08% |
| **Track C: Gate(0.56)+B1** | 54.96 (57.9 / 45.6) | 50.04 | 54.61 | 87.61 | 0.00% / **3.17%** | 15.37% | 1.44 (`0.95×`) | 0.954 / 0.61% | 0.08% |
| **Track B2: On-Policy DPO+SFT ★** | **57.83** (63.6 / 42.5) | 51.71 | 57.24 | **91.78** | **0.00%** / **3.58%** | 14.11% | **1.35** (`0.94×`) | 0.963 / 0.61% | **0.00%** |
| **Track C: Gate(0.21)+B2** | 57.81 (63.6 / 42.4) | **51.74** | **57.33** | 91.23 | **0.00%** / **3.25%** | 13.05% | 1.36 (`0.93×`) | 0.963 / 0.61% | **0.00%** |
| **Track C: Gate(0.50)+B2 ★** | 57.37 (63.7 / 41.1) | 51.00 | 57.30 | 90.09 | **0.00%** / **2.08%** | **10.11%** | 1.37 (`0.90×`) | **0.965** / **0.53%** | **0.00%** |

*(Reference literature context for commercial zero-shot frontier baselines, not executed locally due to $0 API budget: prompt-optimized Claude Sonnet 4.6 reaches 74.59 and Gemini 3.1-Pro reaches 78.32 on BEA-2019 test, arXiv:2609.10810, though standard prompted commercial APIs remain prone to high clean FPR without strict few-shot/gating controls and cost 160×–390× more per 1M tokens.)*

### 4.2 Full vs. AmE-Compatible Benchmark Slices & 95% Confidence Intervals

Filtering British English markers changes scores by only `0.07–1.49` pts across suites (confirming our BrE-neutral training rule neither breaks British text nor games the benchmark):

| Model | CoNLL-14 Full / AmE [95% CI] | W&I Dev Full / AmE [95% CI] | FCE PT-L1 Full / AmE [95% CI] | Clean AmE FPR [Wilson 95% CI] (`Dolly` / `FineWeb` / `Wiki`) |
|---|---|---|---|---|
| **Zero-Shot 14B-FP8** | 43.50 / 43.54 `[41.4, 45.9]` | 37.60 / 37.87 `[36.3, 39.5]` | 41.07 / 41.23 `[34.7, 47.4]` | 50.75% `[47.9, 53.6]` (`54.3% / 52.3% / 45.8%`) |
| **Track A: SFT LoRA** | 55.70 / 55.49 `[52.8, 58.2]` | 52.10 / 51.50 `[49.9, 53.2]` | 56.72 / 55.51 `[50.4, 60.3]` | 6.58% `[5.3, 8.1]` (`11.0% / 8.0% / 0.75%`) |
| **Track B1: Off-Policy DPO** | 55.39 / 55.24 `[52.9, 57.7]` | 51.30 / 50.74 `[49.1, 52.5]` | 56.35 / 55.15 `[50.5, 59.7]` | 8.08% `[6.7, 9.8]` (`12.0% / 10.5% / 1.75%`) |
| **Track B2: On-Policy DPO ★** | **57.90 / 57.83** `[55.1, 60.6]` | 52.19 / 51.71 `[50.0, 53.4]` | 58.73 / 57.24 `[51.9, 62.2]` | **3.58%** `[2.7, 4.8]` (`6.25% / 4.50% / 0.00%`) |
| **Track C: Gate(0.21)+B2** | 57.88 / 57.81 `[55.1, 60.5]` | **52.22 / 51.74** `[50.1, 53.5]` | **58.81 / 57.33** `[52.1, 61.8]` | **3.25%** `[2.4, 4.4]` (`5.50% / 4.25% / 0.00%`) |
| **Track C: Gate(0.50)+B2 ★** | 57.45 / 57.37 `[54.6, 60.3]` | 51.48 / 51.00 `[49.3, 52.9]` | 58.61 / 57.30 `[52.1, 62.0]` | **2.08%** `[1.4, 3.1]` (`3.75% / 2.50% / 0.00%`) |

### 4.3 Unit Economics & Latency Benchmark (NVIDIA L4 @ $0.55/hr, 70% Duty Cycle)

Measured with a pinned vLLM `0.35.0` protocol (20 warmup requests + 500 timed batch-1 requests across mixed clean/dirty sentences, plus full-batch throughput on NVIDIA L4; Track C latencies computed via exact 20,000-draw empirical Monte Carlo combining measured ModernBERT gate `19.48 ms` mean / `20.10 ms` P95 with measured Track B2 batch-1 draws). Commercial frontier API costs use verified Dec 18, 2026 pricing at the observed `3.3:1` input:output token ratio.

| System / API | Batch-1 P50 (ms) | Batch-1 P95 (ms) | Batched Tok/s | Effective $/1M Tokens (Batched) | Savings vs. Gemini 4 Carbon Std |
|---|---:|---:|---:|---:|---:|
| **Gemini 4 Carbon (Standard API, $4/$20)** | API (~800–2500*) | API (~2000–5000*) | API | **$7.721** | 1.0× (baseline) |
| **Gemini 4 Carbon (Batch) / Sonnet 5.5 / GPT-6.2 Sol ($2/$10)** | API | API | API | **$3.860** | 2.0× |
| **Gemini 4 Hydrogen ($1.50/$7.50)** | API | API | API | **$2.895** | 2.7× |
| **Zero-Shot Qwen3-14B-FP8 (L4)** | 1,544.1 | 2,733.5 | 1,469 | $0.1486 | 52× |
| **Zero-Shot Qwen3-30B-A3B W4A16 (L4)** | 322.4 | 544.9 | 5,828 | $0.0375 | 206× |
| **Track B2: On-Policy DPO+SFT 4B (Ungated, L4)** | 869.5 | 1,502.9 | 4,520 | **$0.0483** | **160×** |
| **Track C: Gate(0.21)+B2 @ 70% clean (53.6% SLM)** | 423.5 | 1,419.6 | — | **$0.0309** | **250×** |
| **Track C: Gate(0.50)+B2 @ 50% clean (44.2% SLM)** | **19.48** | 1,353.1 | — | **$0.0263** | **294×** |
| **Track C: Gate(0.50)+B2 @ 70% clean (30.7% SLM)** | **19.48** | 1,253.4 | — | **$0.0198** | **390×** |
| **Track C: Gate(0.50)+B2 @ 95% clean (13.0% SLM)** | **19.48** | **988.7** | — | **$0.0113** | **683×** |

*\*Note on L4 batch-1 latency vs. `30B-A3B`: `Qwen3-4B` ran unquantized in BF16 (8 GB weights, memory-bandwidth bound at ~300 GB/s on L4 → ~870 ms P50), whereas `30B-A3B` ran in W4A16 MoE (only 3B active 4-bit parameters → ~322 ms P50). Quantizing Track B2 to FP8/AWQ-INT4 or serving on an A10G/L40S/H100 cuts batch-1 P50 latency to ~220–350 ms without retraining. Note also that Track C slashes P50 latency immediately at ≥50% clean share (`870 ms → 19.5 ms`) and meaningfully cuts P95 once clean share exceeds 70%, while adding +19.5 ms overhead if traffic is 100% dirty.*

---

## 5. Visual Summary of Experimental Findings

All three publication figures are saved in `reports/final/figures/` and archived in `AI Research`:
- **Figure 1 (`pareto_f05_vs_fpr.png`):** 2×2 Pareto Frontier comparing all 9 models on CoNLL-2014 (AmE) and W&I+LOCNESS Dev (AmE) at full scale (`0–70%` FPR) and zoomed `<10%` Clean FPR with 95% Wilson & cluster-bootstrap error bars.
- **Figure 2 (`benchmark_f05_comparison.png`):** Grouped ERRANT $F_{0.5}$ comparison across all four frozen benchmarks (CoNLL-2014, W&I Dev, FCE PT-L1, and 18-category PT-EN Calques).
- **Figure 3 (`track_c_latency_vs_clean_share.png`):** Track C `ModernBERT-base` gating batch-1 P50/P95 latency collapse and effective batched `$/1M` tokens across 0%–95% clean enterprise traffic shares.

---

## 6. Clean FPR Manual Audit (All 43 Edits of Track B2 on 1,200 Sentences)

Because web-derived "clean" corpora (`dolly_15k`, `fineweb_edu`) contain crowd-authored typos, we manually audited **all 43 sentences** modified by `Track B2` out of 1,200 sentences in `clean_ame_fpr_test`:
- **31 of 43 edits (72%) fixed genuine source errors:** spelling typos (`occured→occurred`, `innacurate→inaccurate`, `delveoped→developed`, `chenged→changed`, `targted→targeted`, `ad→add`, `exist is liquid→exist in liquid`, `a simplice→a simplex`), missing articles/prepositions (`A important→An important`, `is small card→is a small card`, `on internet→on the internet`, `due extreme heat→due to extreme heat`, `low tolerance in→to`, `at risk to→of`), subject-verb agreement (`network that show→shows`, `learning scales are→is`, `metabolism...were→was`, `That mean→means`, `was build→built`), and capitalization (`south of england→England`).
- **12 of 43 edits (1.00% of 1,200 sentences) were genuine false positives or flawed edits:** stylistic preferences (5), calque over-trigger (`actually→currently`, 1), meaning corruption (`cast round lead balls→cast from lead balls`, 1; `eating among other people→eating, among other people,`, 1; plural `clusters→cluster`, 1), intentional humor stripped (`prevent the prevention`, 1), colloquial idiom (`fourth most out of any club`, 1), and misrepaired source typo (`turns in→turns`, missing `tunes in`, 1).
- **Copy-edited prose (`wikitext_103`, 400 sentences):** **0 / 400 edits (0.00% FPR)**.

---

## 7. Failure Mode Taxonomy (25 Verified Concrete Examples)

Every example below is verbatim from `eval_preds/track_b2_onpolicy_dpo_4b/` (and `eval_preds/track_c_gated_b2_fast_4b/` for Track C gate failures).

### Bucket A: Genuine Clean False Positives & Calque Over-Triggers (5 Examples)

1. **False-friend over-trigger (`actually` → `currently`)** — `clean_ame_fpr_test[211]` (`fineweb_edu`)
   - *Source:* `Magnetic north is actually in northern Canada, and that is where compasses point to.`
   - *Track B2:* `Magnetic north is currently in northern Canada, and that is where compasses point to.`
   - *Diagnosis:* Heavy PT-EN false-friend training caused Track B2 to over-trigger on valid contrastive native `actually` (especially near a geographic/temporal fact).
2. **Domain calque over-trigger (`in the area` → `in the field`)** — `wi_dev[3509]` (LOCNESS human-gold 0-edit)
   - *Source:* `In the area of the single currency, again I feel this is inevitable.`
   - *Track B2:* `In the field of the single currency, again I feel this is inevitable.`
   - *Diagnosis:* Over-applied the PT `na área de` → `in the field of` rule to an idiomatic policy essay phrase ("In the area of the single currency").
3. **Participial syntax misparse causing meaning corruption** — `clean_ame_fpr_test[314]` (`fineweb_edu`)
   - *Source:* `To study that topic, we must go back to a time when bullets were cast round lead balls.`
   - *Track B2:* `To study that topic, we must go back to a time when bullets were cast from lead balls.`
   - *Diagnosis:* Misparsed adjective `round` in `cast [round lead balls]` as a broken preposition, silently inverting historical meaning.
4. **Deliberate humor / rhetorical repetition stripped** — `clean_ame_fpr_test[437]` (`dolly_15k`)
   - *Source:* `My first point is that rich people make cactuses to prevent the prevention of desertification, which is a weird statement in itself.`
   - *Track B2:* `My first point is that rich people make cactuses to prevent desertification, which is a weird statement in itself.`
   - *Diagnosis:* Removed intentional playful redundancy ("prevent the prevention") even though the second clause explicitly flagged it as deliberate.
5. **Destructive comma insertion altering semantics** — `clean_ame_fpr_test[1064]` (`dolly_15k`)
   - *Source:* `Well one big reason is that eating among other people is a social activity.`
   - *Track B2:* `Well one big reason is that eating, among other people, is a social activity.`
   - *Diagnosis:* Converted the prepositional modifier "eating among other people" into an ungrammatical parenthetical aside.

### Bucket B: Missed Subtle PT-EN Calques & False Friends (5 Examples)

6. **Missed preposition calque (`focused in` → `focused on`)** — `pt_en_calque_test[54]` (`prepositions`)
   - *Source:* `The photofinish camera was focused in a point approximately 26.86cm forward of the true finish line.`
   - *Gold:* `...was focused on a point...` | *Track B2:* copied verbatim.
   - *Diagnosis:* Dense technical prose + numeric measurements suppressed the model's edit probability below threshold.
7. **Missed gerund-after-verb transfer (`finished to write`)** — `pt_en_calque_test[124]` (`gerund_vs_infinitive`)
   - *Source:* `Rowling finished to write Harry Potter and the Deathly Hallows in January 2007.`
   - *Gold:* `Rowling finished writing Harry Potter...` | *Track B2:* copied verbatim.
   - *Diagnosis:* On-policy conservatism over-suppressed an unambiguous PT infinitive transfer (`terminou de escrever`) embedded in clean encyclopedic prose.
8. **Missed countable quantifier (`how much` → `how many`)** — `pt_en_calque_test[87]` (`agreement_quantifiers`)
   - *Source:* `Many a love-besotted soul has declared they would move the world for their true love, but how much actually accomplish that task in their quest to unite with a lover?`
   - *Gold:* `...but how many actually accomplish...` | *Track B2:* copied verbatim.
   - *Diagnosis:* Long-distance antecedent ("Many a love-besotted soul") masked that `how much` referred to countable people.
9. **Missed bare singular article omission** — `pt_en_calque_test[120]` (`articles_determiners`)
   - *Source:* `It is computer architecture designed to simplify the individual instructions given to the computer to accomplish tasks.`
   - *Gold:* `It is a computer architecture designed to simplify...` | *Track B2:* copied verbatim.
   - *Diagnosis:* Ambiguity between uncountable field ("computer architecture") and countable instance ("a computer architecture").
10. **Missed calque in academic domain (`in the area of Science`)** — `pt_en_calque_test[40]` (`tech_domain_calques`)
    - *Source:* `A PhD degree provides advanced critical thinking, not only in the area of Science that the PhD was achieved, but also generally.`
    - *Gold:* `...not only in the field of Science...` | *Track B2:* copied verbatim.
    - *Diagnosis:* Direct counterpart to Failure #2 — illustrates the razor-thin boundary between acceptable `in the area of` and calqued `na área de`.

### Bucket C: Partial Fixes, Unidiomatic Register & Wrong Repairs (5 Examples)

11. **Compound calque half-fixed (`give a look in` → `take a look in`)** — `pt_en_calque_test[4]` (`light_verb_collocations`)
    - *Source:* `Can you give a look in the pull request?`
    - *Gold:* `Can you take a look at the pull request?` | *Track B2:* `Can you take a look in the pull request?`
    - *Diagnosis:* Repaired the light-verb calque (`give→take`) but left the Portuguese preposition calque (`em→in` instead of `at`).
12. **Time notation calque left unlocalized (`10h`)** — `pt_en_calque_test[17]` (`comparatives_numbers_dates`)
    - *Source:* `Let's meet in the day 15 at 10h.`
    - *Gold:* `Let's meet on the 15th at 10 a.m.` | *Track B2:* `Let's meet on the 15th at 10h.`
    - *Diagnosis:* Fixed the date phrase (`in the day 15→on the 15th`) but failed to convert European/Brazilian `10h` to American `10 a.m.`.
13. **Grammar fixed without softening stiff L2 Slack register** — `pt_en_calque_test[14]` (`register_email_slack`)
    - *Source:* `I'm writing to inform that the deploy failed.`
    - *Gold:* `Quick update: the deploy failed.` | *Track B2:* `I'm writing to inform you that the deploy failed.`
    - *Diagnosis:* Minimal-edit bias prefers a 1-token grammatical patch (`inform you`) over a pragmatic register rewrite — desirable for strict copy-editing, suboptimal if users want Slack-native brevity.
14. **Wrong correction of near-homophone typo (`turns in` vs `tunes in`)** — `clean_ame_fpr_test[832]` (`dolly_15k`)
    - *Source:* `Football is played by 200 countries, and half of the world's population turns in to watch the World Cup.`
    - *Track B2:* `...and half of the world's population turns to watch the World Cup.`
    - *Diagnosis:* Recognized `turns in to watch` was broken, but deleted `in` instead of correcting `turns` → `tunes`.
15. **Broken noun/participle disambiguation** — `pt_en_calque_test[99]` (`articles_determiners`)
    - *Source:* `This is state that reports on the use of monetary assets such as cash and cash equivalents...`
    - *Gold:* `This is a state that reports...` | *Track B2:* `This is stated that reports...`
    - *Diagnosis:* Converted missing-article noun `state` into ungrammatical passive `is stated that reports`.

### Bucket D: Technical Jargon, Acronyms, Meaning Drops & Heavy Corruption (5 Examples)

16. **Silent plurality shift on technical infrastructure term** — `clean_ame_fpr_test[125]` (`dolly_15k`)
    - *Source:* `Common data warehouses can have slow query performance especially when all the data operations happen on the same clusters.`
    - *Track B2:* `...especially when all the data operations happen on the same cluster.`
    - *Diagnosis:* Altered plural `clusters` to singular `cluster`, subtly changing a distributed-systems architectural claim.
17. **Acronym normalization without domain awareness** — `conll2014_test[157]` (`conll2014_test`)
    - *Source:* `The reason behind is that after WOWII the population of China decreased dramatically...`
    - *Gold:* `...after WOWII...` | *Track B2:* `...after WWII...`
    - *Diagnosis:* While `WOWII→WWII` is helpful in an essay, the same prior can corrupt proprietary acronyms, ticker symbols, or code identifiers in enterprise docs.
18. **Temporal phrase silently dropped instead of corrected** — `wi_dev[318]` (`wi_dev`)
    - *Source:* `In the moment I visit the Secondary modern school.`
    - *Gold:* `At the moment I go to a secondary modern school.` | *Track B2:* `I visit the Secondary modern school.`
    - *Diagnosis:* Deleted `"In the moment"` cleanly out of the sentence, losing temporal scoping rather than repairing the preposition.
19. **ALL-CAPS noisy input causing ungrammatical lexical substitution** — `fce_pt_test[133]` (`fce_pt_test`)
    - *Source:* `THIS TECHNOLOGY HAS ALSO IT'S BAD ASPECT, IT MAKES YOU MORE FAR FROM PEOPLE...`
    - *Gold:* `...IT DISTANCES YOU FROM PEOPLE...` | *Track B2:* `...IT MAKES YOU MORE ALONE FROM PEOPLE...`
    - *Diagnosis:* Out-of-distribution ALL-CAPS formatting degraded lexical quality (`MORE ALONE FROM`).
20. **Multi-sentence unspaced run-on under-corrected** — `conll2014_test[331]` (`conll2014_test`)
    - *Source:* `...further enhancements are still constantly upgrading.Empower doctors with advance medical knowledge,doctors are able to diagnose and undergo genetic testing for patients...`
    - *Track B2:* Added missing spaces after periods and fixed `advance→advanced`, but missed `Empower→By empowering`, `upgrading→evolving`, and `undergo→conduct`.
    - *Diagnosis:* When an input packs 4+ dense errors into a single 90-word run-on block, the minimal-edit 4B SLM repairs surface errors and stops short of structural clause fixes.

### Bucket E: Track C Gate Blind Spots & Deep Syntactic Under-Correction (5 Examples)

21. **Track C Gate(0.50) blind spot on grammatically valid false friend (`parents`)** — `pt_en_calque_test[0]`
    - *Source:* `All my parents came to the party.`
    - *Track B2 (ungated):* `All my relatives came to the party.` | *Track C Gate(0.50)+B2:* skipped (`CLEAN`)!
    - *Diagnosis:* ModernBERT sees a syntactically valid sentence and skips the SLM, missing pure lexical false friends (`parentes→relatives`).
22. **Track C Gate(0.50) blind spot on technical false friend (`sensible`)** — `pt_en_calque_test[153]`
    - *Source:* `...connected to the external atmosphere through a sensible air flow meter.`
    - *Track B2 (ungated):* `...through a sensitive air flow meter.` | *Track C Gate(0.50)+B2:* skipped!
    - *Diagnosis:* Even with physics context (`air flow meter`), the 150M encoder gate under-flagged `sensible→sensitive` at `tau=0.50` (caught at conformal `tau=0.211`).
23. **Track C Gate(0.50) blind spot on temporal false friend (`Actually`)** — `pt_en_calque_test[165]`
    - *Source:* `Actually, the IAPT headquarters is located in Bratislava, Slovakia.`
    - *Track B2 (ungated):* `Currently, the IAPT headquarters is located in Bratislava, Slovakia.` | *Track C Gate(0.50)+B2:* skipped!
    - *Diagnosis:* Pragmatic/discourse-level false friends require broader world/register context than a fast encoder gate at high threshold provides.
24. **Under-correction on heavily awkward L2 essay syntax** — `conll2014_test[207]`
    - *Source:* `For an example, if exercising is helpful for family potential disease, we can always look for more chances for the family to go exercise.`
    - *Gold:* `For example, if exercising is helpful reducing family potential disease, we can always look for more chances for the family to do exercise.` | *Track B2:* copied verbatim.
    - *Diagnosis:* Track B2's high precision (`63.6%`) trades off recall (`42.5%`, down from Track A's `47.3%`) on borderline multi-clause awkwardness.
25. **Under-correction on deeply tangled multi-error sentence** — `conll2014_test[221]`
    - *Source:* `If certain disease genetic test is very accurate and it is unavoidable and necessary to get treatment and known by others, it is OK to disclose the result.`
    - *Gold:* `If a certain genetic test is very accurate and it is unavoidable and necessary to get treatment and tell others, it is OK to disclose the result.` | *Track B2:* copied verbatim.
    - *Diagnosis:* Confirms that minimal-edit preference alignment makes the 4B SLM refuse high-uncertainty syntactic reconstructions rather than risk hallucinating meaning.

---

## 8. Decision Rules: When NOT to Use Pasqualina (and Production Roadmap)

### When NOT to Use the SLM
1. **Legal contracts, medical dosages, financial disclosures, or compliance text without deterministic token-locking:** Even at `0.00%` NLI contradiction on clean text and `0.53%–0.61%` on dirty GEC, subtle flips like `clusters→cluster` (#16) or `cast round lead balls→cast from lead balls` (#3) require deterministic diff guards locking numbers, units, proper nouns, and legal terms before auto-applying edits.
2. **Creative fiction, poetry, satire, or deliberately stylized voice:** The model removes intentional rhetorical play (`prevent the prevention`, #4) and normalizes unconventional syntax.
3. **Heavy structural rewriting or CEFR A1/A2 broken prose (>35% tokens corrupted):** When a sentence requires major clause restructuring (#18, #20, #25) or pragmatic tone shifts (#13), route to a larger 14B–30B+ model or frontier API rather than a minimal-edit 4B SLM.
4. **Pure lexical false-friend auditing behind an aggressive Track C gate (`tau >= 0.50`):** If the primary use case is catching grammatically fluent PT-EN false friends (`parents`, `sensible`, `actually`), run **Track B2 ungated** (or conformal `tau=0.211`), NOT `tau=0.50` (#21–#23).
5. **Unmasked code blocks, CLI commands, URLs, or ALL-CAPS logs:** Strip/mask fenced code, inline backticks, URLs, and ALL-CAPS spans before inference (#17, #19).
6. **Direct commercial redistribution of *these specific research weights*:** Because Track A/B2 included W&I+LOCNESS and FCE under Marina's research-only decision, do **not** ship these checkpoint weights in a paid B2B SaaS without first running the commercial-clean rebuild below.

### Next Steps for B2B Commercialization
1. **Commercial-Clean Weight Rebuild (1-command swap):** Replace W&I+LOCNESS and FCE training streams in `scripts/01_prepare_corpora.py` with **C4-200M** (CC BY 4.0) + our synthetic PT-EN calques + permissive clean AmE (`fineweb_edu`, `wikitext_103`, `dolly_15k`), keeping W&I dev, CoNLL-2014, and FCE PT-L1 strictly as held-out evaluation benchmarks.
2. **FP8 / AWQ-INT4 Quantization + Prefix Caching:** Quantize merged Track B2 weights to FP8/INT4 for vLLM to cut ungated L4 batch-1 P50 latency from `870 ms` to `~250–350 ms` while keeping 100% Apache-2.0 serving.
3. **Human-Verified FPR Gold Set & Calque Hard Negatives:** Add ~500 hard-negative native sentences containing legitimate `actually`, `in the area of`, and `sensible` into Track B2's on-policy mining pool to eliminate Failure Bucket A (#1–#2), and have 1–2 native American English reviewers certify the 1,200-sentence FPR set (removing the 31 crowd-source typos found in Section 6).

---

## 9. Reproducible Artifacts & Scripts (`pasquialina-new`)

- **Core Package (`src/pasqualina/`):** `prompts.py`, `dialect.py`, `tokenization.py` (alignment-preserving retokenizer), `m2_utils.py`, `calque_taxonomy.py` (18 categories, 36 curated seeds), `filtering.py`, `metrics.py` (ERRANT 3.0.2 + cluster bootstrap + Wilson CI + unit economics).
- **End-to-End Pipeline (`scripts/`):** `01_prepare_corpora.py` → `02_teacher_pilot.py` → `03_synthesize_data.py` → `04_filter_dataset.py` → `05_train_track_a_sft.py` → `06_train_track_b_dpo.py` → `06b_mine_onpolicy_dpo.py` → `07_train_track_c_gate.py` → `07b_recalibrate_gate.py` → `08_run_inference_and_latency.py` → `08b_score_nli_and_gate_gpu.py` → `09_evaluate_all.py` (supports `--replot_only`).
- **Saved Weights (`models/`, gitignored `.safetensors`, preserved locally):** `track_a_sft_4b`, `track_b_dpo_4b`, `track_b2_onpolicy_dpo_4b`, `track_c_gate_modernbert`.
- **Evaluation Outputs (`reports/final/`):** `pareto_metrics.json`, `failure_taxonomy.json`, `Pasqualina_Final_Report.md`, and `figures/{pareto_f05_vs_fpr,benchmark_f05_comparison,track_c_latency_vs_clean_share}.png`.

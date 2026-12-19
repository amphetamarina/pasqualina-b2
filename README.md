# Pasqualina: a tiny model for careful English editing

Pasqualina edits non-native English into natural American English. It tries to change only the words that need correction. If the input is already natural English, it should return the same text.

The **main model** is **`pasqualina-b2-230m`**, a **230 million parameter** model based on [`LiquidAI/LFM2.5-230M`](https://huggingface.co/LiquidAI/LFM2.5-230M) (`Lfm2ForCausalLM`, hybrid double-gated short-convolution + GQA blocks). It is **17× smaller**, **10.4× faster** at single-request median latency, and **6.8× cheaper** to serve on an NVIDIA L4 than the previous 4B model—while hitting **89.34 F0.5** on Portuguese-to-English calques and **4.83%** clean false positive rate.

- **Main model (230M, ~439 MB BF16):** [marinarosa/pasqualina-b2-230m on Hugging Face](https://huggingface.co/marinarosa/pasqualina-b2-230m)
- **GGUF (`llama.cpp` / Ollama — `Q4_K_M`, `Q8_0`, `F16`):** [marinarosa/pasqualina-b2-230m-GGUF](https://huggingface.co/marinarosa/pasqualina-b2-230m-GGUF)
- **ONNX (`onnxruntime-genai` — `fp16`, `q8`, `q4`, `q4f32`):** [marinarosa/pasqualina-b2-230m-ONNX](https://huggingface.co/marinarosa/pasqualina-b2-230m-ONNX)
- **Higher-capacity reference (4B, ~8 GB BF16):** [marinarosa/pasqualina-b2-4b on Hugging Face](https://huggingface.co/marinarosa/pasqualina-b2-4b) — complete merged weights that passed a full tensor audit and fresh-download GPU inference test ([weight verification](reports/final/model_weight_verification.json), [publication test](reports/final/model_publication_test.json)).

## What the model does

The model has two goals:

1. Fix grammar, word choice, and Brazilian Portuguese influence with the smallest useful edit.
2. Leave natural English unchanged instead of rewriting it.

| Input | Desired output | Why |
|---|---|---|
| `Can you make a question about the deploy?` | `Can you ask a question about the deploy?` | `Make a question` is a Portuguese-influenced phrase. `Ask a question` is natural English. |
| `The deployment completed successfully.` | `The deployment completed successfully.` | The sentence is already natural. The model should copy it. |
| `I depend of the cache for this test.` | `I depend on the cache for this test.` | Only the preposition changes. The technical meaning stays the same. |

The model can still miss errors or make unwanted edits, so review its output before using it in important text.

## Run the model

### Fastest way: 146 MB `Q4_K_M` GGUF (`llama.cpp`)

This is the smallest, fastest, and most efficient way to run `pasqualina-b2-230m` locally—**207.8 / 42.5 tok/s** on CPU (`llama-bench`), **73.0 ms P50** on a T4 GPU, **52.57** CoNLL-14 AmE F0.5, **89.41** PT-EN calque F0.5, and **4.08%** Clean FPR. The script automatically sets `temperature=0.0` and `repeat_penalty=1.0` (overriding LFM2.5's inherited `1.05` default) and auto-detects GPU offload when supported.

```bash
pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
  "llama-cpp-python>=0.3.38" huggingface_hub

# Demo examples
python examples/inference_gguf.py

# Single sentence (clean stdout, optional --stats to stderr)
python examples/inference_gguf.py --stats "Can you make a question about the deploy?"

# Pipe lines or stay warm in memory
printf "I depend of the cache.\nThe deployment completed successfully.\n" | python examples/inference_gguf.py --stdin
python examples/inference_gguf.py --interactive

# Optional: lossless 8-bit or FP16, or local .gguf file
python examples/inference_gguf.py --quant q8_0 "I depend of the cache."
python examples/inference_gguf.py --model-path ./pasqualina-b2-230m-q4_k_m.gguf "I depend of the cache."
```

Prefer the standalone `llama-server` binary? Pass **`--repeat-penalty 1.0`**:

```bash
llama-server -m pasqualina-b2-230m-q4_k_m.gguf --port 8080 --repeat-penalty 1.0
```

### PyTorch / Hugging Face (`transformers >= 5.0`)

Because `pasqualina-b2-230m` is only **439 MB in BF16**, it also runs comfortably directly via `transformers >= 5.0` (required for `LiquidAI/LFM2.5-230M`):

```bash
pip install torch "transformers>=5.0"
python examples/inference.py
python examples/inference.py "I depend of the cache for this test."
```

In Python:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "marinarosa/pasqualina-b2-230m"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else "cpu",
)

messages = [
    {
        "role": "system",
        "content": "Edit the text for natural American English grammar and idiom using the fewest possible changes. If no changes are needed, output the text verbatim.",
    },
    {"role": "user", "content": "Can you make a question about the deploy?"},
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    output = model.generate(
        **inputs, max_new_tokens=256, do_sample=False, repetition_penalty=1.0
    )
answer = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(answer, skip_special_tokens=True))
```

## Main results

Higher F0.5 is better. Lower false positive rates and latency are better. All scores below use the same frozen **American English-compatible** evaluation slices and **NVIDIA L4** hardware (`vLLM 0.35.0`).

| Model | Params | CoNLL-14 F0.5 (P / R) | W&I F0.5 | FCE PT-L1 F0.5 | PT-EN calque F0.5 | Clean FPR | LOCNESS 0-edit FPR | P50 / P95 (L4) | Batched tok/s | Est. $/1M tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zero-shot LFM2.5-230M | 230M | 29.54 (43.9 / 12.8) | 20.15 | 20.31 | 36.59 | 6.67% | 19.58% | 79.1 / 132.4 ms | 40,801 | $0.0053 |
| Track A: 230M SFT (`lr=5e-5`) | 230M | 51.17 (59.2 / 33.2) | 42.30 | 48.46 | 86.03 | 6.50% | 16.84% | 83.5 / 136.6 ms | 31,601 | $0.0069 |
| **Track B2: 230M on-policy DPO+SFT (main)** | **230M** | **52.36 (64.1 / 30.2)** | **42.48** | **48.71** | **89.34** | **4.83%** | **13.26%** | **83.3 / 136.7 ms** | **30,568** | **$0.0071** |
| Track B2: 230M ultra-safe (`base 2e-5`) | 230M | 47.52 (65.8 / 22.5) | 39.76 | 48.64 | 87.73 | 3.17% | 7.58% | 81.5 / 135.0 ms | 31,300 | $0.0070 |
| Track A: 4B SFT (reference) | 4B | 55.49 (58.0 / 47.3) | 51.50 | 55.51 | 89.20 | 6.58% | 20.42% | 870.5 / 1,502.6 ms | 4,466 | $0.0489 |
| Track B2: 4B on-policy DPO+SFT (reference) | 4B | 57.83 (63.6 / 42.5) | 51.71 | 57.24 | 91.78 | 3.58% | 14.11% | 869.5 / 1,502.9 ms | 4,520 | $0.0483 |

Key comparisons for the main 230M model (`b2_230m_w05_lr2e6`):
- **PT-EN calques:** **89.34 F0.5** (95% CI `[85.53, 93.21]`) — beats `track_a_sft_4b` (`89.20`) and overlaps 4B B2's CI (`[87.67, 95.24]`). Mean token edit distance is **1.42** vs. **1.36** gold.
- **Precision & restraint:** Higher CoNLL-14 precision (**64.1%** vs. 63.6%), lower LOCNESS zero-edit FPR (**13.26%** vs. 14.11%), lower W&I zero-edit FPR (**11.12%** vs. 11.71%), and lower CoNLL-14 NLI contradiction >0.5 (**0.53%** vs. 0.61%) than 4B B2.
- **Speed & cost:** **10.4× faster P50**, **11.0× faster P95**, **6.8× higher batched throughput**, and **6.8× cheaper** ($0.0071 vs. $0.0483 per 1M tokens at $0.55/hr L4, 70% duty cycle).
- **Trade-off vs. 4B:** Lower recall on complex multi-error learner essays (CoNLL-14 recall 30.2% vs. 42.5%; W&I F0.5 42.48 vs. 51.71). Use `marinarosa/pasqualina-b2-4b` if maximum learner-essay recall matters more than latency and footprint.
- **Unfiltered scores (230M main):** CoNLL-14 **52.14**, W&I **42.38**, FCE PT-L1 **48.27**. Clean FPR by source: WikiText **1.50%**, FineWeb-Edu **5.50%**, Dolly-15k **7.50%**.

See the [LFM2.5-230M report](reports/lfm25_230m_final/Pasqualina_LFM25_230M_Report.md), [230M Pareto metrics](reports/lfm25_230m_final/pareto_metrics.json), [GGUF/ONNX export verification](reports/lfm25_230m_final/export_verification.json), [230M failure taxonomy](reports/lfm25_230m_final/failure_taxonomy.json), and the earlier [4B research report](reports/final/Pasqualina_Final_Report.md).

## Quantized exports (GGUF & ONNX)

All exports were verified on the **full** 2,702-sentence regression suite (`190` PT-EN calques, `1,200` Clean AmE, `1,312` CoNLL-14) on an NVIDIA T4. For GGUF/`llama.cpp`, always pass **`--repeat-penalty 1.0`** (overriding LFM2.5's inherited `1.05` default, which raises Clean FPR from `4.0% → 7.0%`).

| Runtime | Format | Size | CoNLL-14 AmE F0.5 (P / R) | PT-EN calque F0.5 | Clean FPR | T4 P50 / P95 | CPU `llama-bench` |
|---|---|---:|---:|---:|---:|---:|---:|
| `llama.cpp` | **`q4_k_m` GGUF (`rep=1.0`)** | **146.3 MiB** | **52.57** (63.9 / 30.7) | **89.41** | **4.08%** | **73.0 / 141.8 ms** | **207.8 / 42.5 tok/s** |
| `llama.cpp` | `q8_0` GGUF (`rep=1.0`) | 235.2 MiB | **52.61** (65.3 / 29.6) | 88.72 | **4.00%** | 75.0 / 145.2 ms | 92.1 / 28.8 tok/s |
| `llama.cpp` | `f16` GGUF (`rep=1.0`) | 440.5 MiB | **52.64** (65.3 / 29.6) | 88.86 | **4.08%** | 102.1 / 198.4 ms | 151.7 / 19.7 tok/s |
| `onnxruntime-genai` | **`fp16` ONNX** | 453.8 MiB | **52.66** (65.4 / 29.6) | 88.86 | **4.17%** | **77.3 / 133.1 ms** | — |
| `onnxruntime-genai` | **`q8` ONNX (default)** | 284.8 MiB | **52.64** (65.3 / 29.6) | 88.86 | **4.17%** | 199.4 / 376.4 ms | — |
| `onnxruntime-genai` | `q4` ONNX | 214.7 MiB | 52.16 (62.9 / 31.0) | 86.57 | 5.33% | 199.8 / 379.7 ms | — |
| `onnxruntime-genai` | `q4f32` ONNX | 384.5 MiB | 50.68 (59.2 / 32.2) | 84.92 | 5.42% | 215.0 / 398.6 ms | — |

## How training worked (230M Path A)

We ran only the winning pipeline from the 4B study (**Track A SFT → on-policy mistake mining → Track B2 DPO+SFT**), skipping Track B1 (offline DPO hurt Clean FPR on 4B) and Track C (ModernBERT-base 149M is nearly as large as LFM2.5-230M itself):

- **Data:** 32,000 SFT pairs (exact **25% clean identity**) built from W&I+LOCNESS, FCE, clean AmE (WikiText-103, FineWeb-Edu, Dolly-15k), and synthetic PT-EN calques—expanded with **113 opt-in phrase-level PT-EN backward rules** (`PASQ_EXTENDED_CALQUES=1`, raising rule-corrupted calques from 1,695 → 2,233 while keeping `pt_en_calque_test` frozen).
- **Track A (full fine-tuning SFT):** `lr=5e-5`, 2 epochs, batch size 32, BF16, `completion_only_loss=True` (`eval_loss=0.1218`, ~6 min on L4, 8.36 GB peak VRAM).
- **On-policy mining:** Scanned training-only clean/dirty pools with `track_a_sft_230m_lr5e5` via vLLM (strictly leak-free against eval/val).
- **Track B2 (full fine-tuning DPO+SFT):** `loss_type=[sigmoid, sft]`, `loss_weights=[1.0, 0.5]`, `beta=0.2`, `lr=2e-6`, 1 epoch, `precompute_ref_log_probs=True` (~3.5 min on L4, 5.14 GB peak VRAM).
  - *Ablation insight:* The 4B recipe (`w=[1.0, 0.25]` on `lr=2e-5` Track A) drove reward margin to `4.05` and collapsed CoNLL-14 recall (`34.8% → 22.5%`). Raising Track A LR to `5e-5` and using `w=[1.0, 0.5]` preserved recall while keeping Clean FPR under 5%.
- **Total Colab cost:** **7.15 compute units** on an NVIDIA L4 (including corpus rebuild, 30B synthesis/filtering, 3 SFT runs, 2 mining passes, 7 DPO runs, 10 vLLM evals, NLI, and bootstrap plots).

## Understanding the benchmarks

- **ERRANT 3.0.2 & F0.5:** Aligns system edits against human references. F0.5 weights precision twice as heavily as recall because unnecessary edits frustrate users.
- **CoNLL-2014 / W&I+LOCNESS / FCE PT-L1:** Standard learner GEC benchmarks (`FCE PT-L1` holds out Portuguese-speaking learners). Valid British spellings are excluded from American English-compatible slices.
- **PT-EN calques:** Project-built 190-sentence test across 18 Portuguese-to-English interference categories (e.g., `make a question`, `depend of`, `actually` for `currently`).
- **Clean FPR:** Percentage of already acceptable sentences modified (strict NFC match).
- **NLI contradiction:** Bidirectional `DeBERTa-v3-base-mnli-fever-anli` warning check for meaning shifts (cannot guarantee no subtle meaning change).

## When not to use this model

- Do not apply edits automatically to legal, medical, financial, or compliance text.
- Do not use it for fiction, poetry, jokes, or deliberate unusual wording without review.
- Do not expect full reconstruction of heavily broken or long multi-error sentences (use `pasqualina-b2-4b` or a larger model/human editor).
- Mask code, URLs, commands, identifiers, and exact tokens before inference.

## Repository map

- `configs/lfm25_230m.yaml` / `configs/project.yaml`: 230M main and 4B reference configs.
- `examples/inference_gguf.py`: fastest local runner (`Q4_K_M` GGUF via `llama-cpp-python`, with `--stdin`, `--interactive`, `--stats`, and `repeat_penalty=1.0`).
- `examples/inference.py`: load `marinarosa/pasqualina-b2-230m` via `transformers` and edit text.
- `src/pasqualina/`: prompts, dataset filters, token alignment, extended PT-EN calque taxonomy, and ERRANT metric code.
- `scripts/smoke_test_lfm25.py`: pre-flight token, padding-mask (`right`/`left`), and vLLM check for `Lfm2ForCausalLM`.
- `scripts/run_lfm25_230m.sh`: resumable Path A Colab pipeline driver for `LFM2.5-230M`.
- `scripts/01_prepare_corpora.py` – `scripts/09_evaluate_all.py`: data prep, synthesis, filtering, full-FT/LoRA SFT, on-policy mining, full-FT/LoRA DPO+SFT, inference/latency, NLI scoring, and Pareto evaluation.
- `reports/lfm25_230m_final/`: 230M report, metrics, failure taxonomy, and figures comparing 230M vs. 4B.
- `reports/final/`: original 4B study report, metrics, failure taxonomy, and figures.

## Reproduce the reported plots

```bash
pip install -e .
python -m spacy download en_core_web_sm
python scripts/09_evaluate_all.py --out_dir reports/lfm25_230m_final --replot_only
```

## License and intended use

- **Source code:** Apache-2.0.
- **Base model:** `LiquidAI/LFM2.5-230M` uses the **LFM Open License v1.0** (Apache-2.0-based; free for research and commercial entities under **$10M USD annual revenue**).
- **Published weights (`pasqualina-b2-230m` and `pasqualina-b2-4b`):** **Research-only**. Training data included W&I+LOCNESS and FCE, which carry non-commercial research licenses. A commercial release requires retraining on commercially usable data (e.g., filtered C4-200M + Apache-2.0 teacher-synthesized L2 errors + clean AmE).

# Pasqualina: a small model for careful English editing

Pasqualina edits non-native English into natural American English. It tries to change only the words that need correction. If the input is already natural English, it should return the same text.

This repository contains the training code, evaluation code, measured results, and examples of failures. The best model is Track B2, a 4 billion parameter model based on Qwen3-4B-Instruct-2507.

**Download the merged model:** [marinarosa/pasqualina-b2-4b on Hugging Face](https://huggingface.co/marinarosa/pasqualina-b2-4b)

The Hugging Face repository contains the complete merged weights. You do not need to download or merge adapters yourself. The published checkpoint passed a full tensor audit and a fresh-download GPU inference test. The verification records are in `reports/final/model_weight_verification.json` and `reports/final/model_publication_test.json`.

## What the model does

The model has two goals:

1. Fix grammar, word choice, and Brazilian Portuguese influence with the smallest useful edit.
2. Leave natural English unchanged instead of rewriting it.

For example:

| Input | Desired output | Why |
|---|---|---|
| `Can you make a question about the deploy?` | `Can you ask a question about the deploy?` | `Make a question` is a Portuguese-influenced phrase. `Ask a question` is natural English. |
| `The deployment completed successfully.` | `The deployment completed successfully.` | The sentence is already natural. The model should copy it. |
| `I depend of the cache for this test.` | `I depend on the cache for this test.` | Only the preposition changes. The technical meaning stays the same. |

These examples explain the intended behavior. They are not a guarantee for every input. The model can miss errors or make an unwanted edit, so review its output before using it in important text.

## Run the model

A GPU with at least 16 GB of memory is recommended for BF16 inference. The full model has about 8 GB of BF16 weights. CPU inference works but is slow and needs more system memory.

```bash
pip install torch transformers
python examples/inference.py
python examples/inference.py "I depend of the cache for this test."
```

The example uses the same system prompt as training and deterministic decoding. Deterministic decoding means that the same input and software produce the same output. It makes evaluation and debugging easier.

To use the model in Python:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "marinarosa/pasqualina-b2-4b"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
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
    output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
answer = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(answer, skip_special_tokens=True))
```

## Main results

The table compares the original models without task-specific training, the supervised model, and two preference-trained versions. Higher F0.5 scores are better. Lower false positive rates are better.

| Model | CoNLL-14 F0.5 | Portuguese calque F0.5 | Clean text changed | Typical single-request latency |
|---|---:|---:|---:|---:|
| Qwen3-4B, no fine-tuning | 26.70 | 37.34 | 65.00% | 834 ms |
| Qwen3-14B-FP8, no fine-tuning | 43.54 | 53.69 | 50.75% | 1,544 ms |
| Track A: supervised fine-tuning | 55.49 | 89.20 | 6.58% | 870 ms |
| Track B1: offline preference training | 55.24 | 88.93 | 8.08% | 869 ms |
| **Track B2: on-policy preference training** | **57.83** | **91.78** | **3.58%** | **870 ms** |

All measurements used an NVIDIA L4 GPU. Latency is the median for one request, not a throughput measurement. The model reached 4,520 input and output tokens per second with batched requests on the L4. The report gives the full latency and cost method.

The 3.58% clean-text number counts every changed sentence. A manual review found that 31 of the 43 changes fixed real errors in the source text. The remaining 12 changes were unwanted or incorrect. This means that the estimated rate of unwanted edits was about 1% on that test set. This review does not remove the risk on other kinds of text.

The model also left all 400 tested WikiText sentences unchanged. It still changed 14.11% of native student essay sentences that had no gold correction. The model is therefore not ready for automatic editing without human review.

## Understanding the benchmarks

**Grammatical error correction, or GEC**, means correcting grammar and usage in text. A correction can be natural English but still be a bad result if it changes the meaning or rewrites text that was already correct.

**ERRANT** is a standard tool that aligns a system's edits with human reference edits. It counts correct edits, unnecessary edits, and missed edits. Version 3.0.2 was used here.

**Precision** asks: of the edits the system made, how many were correct? **Recall** asks: of the corrections needed, how many did the system find?

**F0.5** combines precision and recall. It gives precision twice the weight of recall. This matters because an editor that makes many unnecessary changes is frustrating to use. F0.5 is not a percentage of correct sentences.

For example, if a system makes 10 edits and 6 are correct, precision is 60%. If the human references contain 20 required edits and the system finds 6, recall is 30%. F0.5 is about 51.4.

**CoNLL-2014** is a standard GEC test set. It contains 1,312 sentences from 50 student essays with two annotators. It tests general learner errors, not only Portuguese influence.

**W&I+LOCNESS** contains learner writing and native-speaker writing. The development set has 4,384 sentences. **FCE PT-L1** is our held-out set of 358 sentences from 18 Portuguese-speaking learners' FCE essays.

**PT-EN calques** are words or sentence patterns copied too directly from Portuguese into English. Examples include `make a question`, `depend of`, and `actually` used to mean `currently`. Our test has 190 examples across 18 error categories. It was built for this project and is not an independent public benchmark.

**Clean false positive rate** is the percentage of already acceptable sentences that the model changes. Lower is better. A model that copies clean text exactly gets 0%.

The British and American English distinction matters. Some reference corpora accept British spellings such as `colour` and `analyse`. Valid British English was not treated as an error. The main table uses sentences compatible with the American English target. The full report also gives unfiltered results and confidence intervals.

**Natural language inference, or NLI**, checks whether one sentence entails or contradicts another. We used it as an automated warning for meaning changes. It can miss subtle changes, so it does not replace human review.

## How training worked

**Supervised fine-tuning, or SFT**, teaches the model with input and desired output pairs. Track A used 32,000 pairs. One quarter contained clean input with the same text as the target. This taught the model to copy acceptable text.

**LoRA** means Low-Rank Adaptation. Instead of changing every model weight during training, LoRA learns small matrices for selected layers. This reduces training memory and produces a small adapter. The published Hugging Face model has those adapter changes merged into the base weights for easy use.

**Direct Preference Optimization, or DPO**, trains on pairs of possible answers. The preferred answer is the minimal correction. The other answer preserves the meaning but edits too much. We also kept an SFT loss to reduce the chance that training damages the preferred answer.

Track B1 used synthetic over-edits. It performed worse than Track A on clean text. Track B2 instead collected real mistakes made by Track A: unwanted edits to clean text and excessive edits to incorrect text. This is called **on-policy** training because the negative examples come from the model's own current behavior. Track B2 used 10,641 such preference examples and improved both correction quality and copying behavior.

**Gating** is an optional step that decides whether text needs editing before calling the large model. We trained a ModernBERT classifier for this purpose. A fast threshold skipped 90.4% of clean requests and reduced median latency from 869.5 ms to 19.48 ms on mixed traffic. It also missed some valid-looking false friends such as `parents` used for `relatives`. Use Track B2 without the gate when catching those errors matters.

## Cost and latency

Batch processing on the L4 cost an estimated **$0.0483 per million input and output tokens** for Track B2. This estimate assumes an L4 price of $0.55 per hour and 70% utilization. It is not a quote from a hosting provider and does not include engineering, storage, or review costs.

Single-request Track B2 latency was 869.5 ms at the median and 1,502.9 ms at the 95th percentile. P95 means that 95% of measured requests were at or below that time. It is important because a small number of slow requests can make a product feel unreliable even when the median is good.

The report includes results for different clean-traffic percentages and compares these estimates with API list prices. No commercial API was used for training or evaluation.

## When not to use this model

- Do not apply edits automatically to legal, medical, financial, or compliance text. The model can change a technical detail even when most of the sentence is correct.
- Do not use it for fiction, poetry, jokes, or deliberate unusual wording without review. It may remove intentional style.
- Do not expect it to rebuild very broken or long multi-error sentences. It often makes a partial correction or leaves the text unchanged.
- Mask code, URLs, commands, identifiers, and other text that must remain exact before inference.
- Do not use the fast gate when Portuguese false friends are a priority. The gate can classify a grammatical but incorrect sentence as clean.

The [failure taxonomy](reports/final/failure_taxonomy.json) and [full report](reports/final/Pasqualina_Final_Report.md) contain 25 concrete failure examples with the source text, model output, and explanation.

## Repository map

- `examples/inference.py`: load the published model and edit text.
- `configs/project.yaml`: model names, data filters, and training settings.
- `src/pasqualina/`: prompts, dataset filters, token alignment, calque categories, and metric code.
- `scripts/01_prepare_corpora.py`: prepare corpora and evaluation sets.
- `scripts/03_synthesize_data.py`: generate synthetic Portuguese-influenced examples.
- `scripts/04_filter_dataset.py`: filter candidates for meaning preservation and edit size.
- `scripts/05_train_track_a_sft.py`: supervised LoRA training.
- `scripts/06_train_track_b_dpo.py`: preference training with an SFT loss.
- `scripts/06b_mine_onpolicy_dpo.py`: collect Track A mistakes for Track B2.
- `scripts/07_train_track_c_gate.py`: train the optional edit detector.
- `scripts/08_run_inference_and_latency.py`: generate outputs and measure latency.
- `scripts/09_evaluate_all.py`: calculate benchmark results and plots.
- `reports/final/`: full report, metrics, failure examples, and figures.

Training scripts require a suitable GPU and additional packages such as TRL, PEFT, and vLLM. They are the exact research scripts, not a one-command hosted training service. Paths in the run scripts reflect the Colab environment used for the experiments and need adjustment for another machine.

## Reproduce the reported tables

Install the evaluation dependencies and the spaCy model, then run:

```bash
pip install -e .
pip install vllm==0.35.0 trl==1.20.0 peft==0.22.0
python -m spacy download en_core_web_sm
python scripts/09_evaluate_all.py --out_dir reports/final --replot_only
```

The plot-only command reads the saved metrics and does not rerun model inference. A full reproduction needs the prepared evaluation data, predictions, and trained checkpoints. Large data files and weights are not duplicated in GitHub. The best merged checkpoint is on Hugging Face.

## License and intended use

The source code is Apache-2.0. The base Qwen model is also Apache-2.0.

This specific model checkpoint is **research-only**. Its training data included W&I+LOCNESS and FCE, which have non-commercial research licenses. Do not assume that you can use this checkpoint in a paid product. A commercial version needs a new training run with commercially usable data, such as C4-200M, plus a fresh license review.

No commercial API budget was used. The experiments consumed 25.98 Colab compute units, all on an NVIDIA L4.

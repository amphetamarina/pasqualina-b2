# Pasqualina research report

Date: December 19, 2026

Model: [marinarosa/pasqualina-b2-4b on Hugging Face](https://huggingface.co/marinarosa/pasqualina-b2-4b)

Code: [amphetamarina/pasqualina-new on GitHub](https://github.com/amphetamarina/pasqualina-new)

## 1. Summary

Pasqualina is a 4 billion parameter model that edits non-native English into natural American English. It is designed to make small corrections and to copy already natural text without changes.

The best model is Track B2. It starts with Qwen3-4B-Instruct-2507, learns from supervised examples, and then learns from its own unwanted edits. On the main GEC test it scored 57.83 F0.5. On our Portuguese-to-English calque test it scored 91.78 F0.5. It changed 3.58% of the 1,200 sentences in the clean American English test.

A manual review of those 43 changes found that 31 fixed real errors in the source text. The remaining 12 were unwanted or incorrect. The estimated unwanted-edit rate on that test was therefore about 1%. This is a useful result, but it is not a guarantee for other text. The model still changed 14.11% of native student essay sentences that had no reference correction.

The best model is available as merged BF16 weights. The code, metrics, figures, and failure examples are in the GitHub repository.

Important license limit: this checkpoint used W&I+LOCNESS and FCE during training. Those datasets have non-commercial research licenses. This checkpoint is for research, not for an unreviewed commercial product.

The project spent 25.98 Colab compute units and no commercial API money. All training and measured inference used an NVIDIA L4 with 24 GB of memory.

## 2. A concrete example

Consider this input:

```text
Can you give a look in the pull request?
```

A natural minimal correction is:

```text
Can you take a look at the pull request?
```

The correction changes `give` to `take` and `in` to `at`. It keeps the request, the technical object, and the casual register.

An over-edited answer might be:

```text
Could you please review the pull request when you have a moment?
```

This is grammatical and polite, but it changes the structure, adds a time condition, and makes the request more formal than necessary. Minimal-edit training teaches the model to prefer the first correction.

For an already natural input such as:

```text
The pull request is ready for review.
```

the desired output is exactly the same sentence.

## 3. Concepts and metrics

### Grammatical error correction

Grammatical error correction, or GEC, means correcting grammar and usage. In this project it also includes unnatural word choice caused by Portuguese. A correction is not useful if it changes the technical meaning or rewrites acceptable text.

### ERRANT, precision, recall, and F0.5

ERRANT is a standard GEC evaluation tool. It aligns system edits with human reference edits. A true positive is an edit that matches a reference. A false positive is an unnecessary system edit. A false negative is a required edit that the system missed.

Precision is:

```text
correct system edits / all system edits
```

Recall is:

```text
correct system edits / all required reference edits
```

F0.5 combines the two while giving precision twice the weight of recall:

```text
F0.5 = 1.25 * precision * recall / (0.25 * precision + recall)
```

A system that makes 10 edits, 6 of which are correct, has precision of 60%. If the references require 20 edits and the system finds 6, recall is 30%. Its F0.5 is about 51.4.

This weighting is appropriate for an editor because unnecessary edits can be more annoying than a missed correction. F0.5 is not a percentage of correct sentences.

We used ERRANT 3.0.2. We also preserved the token alignment used by the reference files. Naive spaCy retokenization lost about 3 F0.5 points because it split some words differently. Our alignment code recovered 99.5% to 99.8% of the raw reference ceiling on CoNLL-2014 and W&I development data.

### Clean false positive rate

The clean false positive rate is the percentage of acceptable sentences that the model changes. Exact text comparison is used after Unicode normalization and removal of leading and trailing whitespace.

For example, changing `colour` to `color` in otherwise valid British text would count as an unwanted change for the clean test, even though both spellings are valid. For this reason, valid British English was excluded from the American English target slices instead of being treated as a grammar error.

### Edit distance

Edit distance measures how many changes are needed to turn one string into another. We used character-level normalized Levenshtein distance to filter training pairs. Token-level distance was also measured on the calque test.

Track B2 had a mean token edit distance of 1.35 on that test, compared with 1.36 for the reference corrections. A low distance alone is not enough: one changed token can still alter a number, a technical term, or the meaning.

### Natural language inference

Natural language inference, or NLI, predicts whether one text entails or contradicts another. We ran an NLI model in both directions to look for meaning changes. This is an automated warning, not proof that two texts mean the same thing. It can miss subtle changes in technical or legal text.

### Latency and cost

P50 latency is the median request time. P95 latency is the time at or below which 95% of requests completed. P95 matters because slow outliers affect real users even when the median is acceptable.

The latency protocol used vLLM 0.35.0, 20 warm-up requests, and 500 measured single requests. Throughput was measured separately with batches. The self-hosted cost estimate is:

```text
cost per 1M tokens =
GPU hourly price * 1,000,000 /
(3,600 * tokens per second * utilization)
```

The cost estimates assume $0.55 per L4 hour and 70% utilization. They exclude engineering, storage, and human review. Commercial API figures are price-list comparisons, not measured API runs.

## 4. Test sets

| Test set | Size | What it tests |
|---|---:|---|
| CoNLL-2014 | 1,312 sentences; 1,290 in the American English slice | General learner GEC, 50 essays and two annotators |
| W&I+LOCNESS development | 4,384 sentences; 4,119 in the American English slice | GEC across proficiency levels and native writing |
| FCE PT-L1 | 358 sentences; 329 in the American English slice | Held-out writing by Portuguese-speaking learners |
| PT-EN calque test | 190 sentences | 18 Portuguese-to-English error categories |
| Clean American English test | 1,200 sentences | Unwanted edits to technical, question-answer, and edited prose |
| LOCNESS zero-edit set | 475 American English sentences | Unwanted edits to native student essays |
| W&I zero-edit set | 1,511 American English sentences | Unwanted edits in human-annotated text |
| Gate calibration set | 2,000 clean sentences | Selection of gate thresholds |

The calque test was built for this project. It is not an independent public benchmark. It includes false friends such as `actually` used for `currently`, preposition transfer such as `depends of`, light-verb phrases such as `make a question`, article errors, word order, tense, register, and time-format transfer.

Training and evaluation documents were separated. Training pools were checked for shared 13-word sequences against evaluation sets to reduce leakage.

British English is valid English and was not treated as an error. The main tables show American English-compatible slices. The full report also keeps the unfiltered scores so readers can see the effect of this choice.

## 5. Data preparation

The supervised data contained 32,000 pairs. Exactly 25% had identical input and target text. The rest included W&I and FCE corrections plus synthetic Portuguese-influenced examples.

Synthetic data used an open teacher model on the L4. It covered 18 calque categories in technical, business, and conversational contexts. Negative preference examples included longer rewrites, same-length stiff paraphrases, and shorter rewrites. This variety reduced the chance that DPO would learn the simple rule that shorter text is always better.

Candidate pairs passed these filters:

- A BGE embedding similarity floor of 0.85. This was only a coarse filter because embedding similarity can miss meaning changes.
- Bidirectional DeBERTa-v3 NLI. Contradiction below 0.10 passed automatically, 0.10 to 0.50 needed review, and 0.50 or above was rejected.
- Character-level normalized edit distance of at most 0.35, or 0.50 for inputs shorter than 10 tokens.
- Duplicate removal and a check that the over-edited answer changed more text than the minimal answer.

Track B2 did not reuse the teacher's over-edits. It mined Track A's actual mistakes from training-only text. The resulting 10,641 preference examples included 2,247 unwanted edits to clean text, 1,844 excessive edits to incorrect text, 800 wrong edits, and 5,750 supporting examples. Evaluation documents were excluded from the mining pool.

## 6. Training methods

### Supervised fine-tuning and LoRA

Supervised fine-tuning, or SFT, learns from input and target pairs. Track A used 32,000 examples for two epochs.

Low-Rank Adaptation, or LoRA, adds small trainable matrices to selected model layers. It avoids storing and updating a separate copy of every weight during training. The experiment used rank 16, alpha 32, dropout 0.05, and all seven attention and MLP projection types. The published Hugging Face model merges these changes into standard weights.

### Preference training

Direct Preference Optimization, or DPO, compares a preferred answer with a rejected answer. Here the preferred answer is a minimal correction or an exact copy. The rejected answer changes too much text.

The training also included an SFT loss on the preferred answer. This helps prevent preference training from reducing the probability of the correct answer.

Track B1 used offline synthetic negatives. Its rejected answers were already very unlikely under Track A, so the preference task was too easy. It increased the clean-text change rate from 6.58% to 8.08%.

Track B2 used on-policy negatives, meaning mistakes produced by Track A itself. These examples gave a useful training signal. Track B2 improved the GEC score and reduced unwanted edits at the same time.

### Optional gate

Track C is a ModernBERT-base classifier that predicts `CLEAN` or `NEEDS_EDIT`. Clean text can skip the 4B model. A conformal calibration procedure selected a threshold using a separate clean set.

The fast gate reduced median latency but missed some grammatical sentences with incorrect word choice. For example, it could treat `All my parents came to the party` as clean even when `parents` meant `relatives`. Use the ungated model when this kind of false friend matters.

### Training configuration

| Track | Main settings | Result of training |
|---|---|---|
| Track A | LoRA SFT, learning rate 1e-4, 2 epochs, effective batch 32 | 32,000 examples, 2,000 steps, best validation loss 0.0856 |
| Track B1 | DPO plus SFT, weights 1.0 and 1.0, beta 0.1, learning rate 5e-6 | 17,732 examples, 555 steps |
| Track B2 | DPO plus SFT, weights 1.0 and 0.25, beta 0.2, learning rate 2e-6 | 10,641 examples, 333 steps |
| Track C | ModernBERT-base, learning rate 3e-5, 3 epochs | 32,000 training examples; gate P50 19.43 ms |

All language-model tracks used BF16 and the same deterministic editing prompt.

## 7. Main results

Higher F0.5 is better. Lower clean FPR is better. Scores below use the American English-compatible slices.

| Model | CoNLL-14 F0.5, precision / recall | W&I F0.5 | FCE PT-L1 F0.5 | PT-EN calque F0.5 | Clean FPR | LOCNESS zero-edit FPR |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B, zero-shot | 26.70, 24.1 / 47.1 | 25.62 | 25.42 | 37.34 | 65.00% | 78.11% |
| Qwen3-30B-A3B, zero-shot | 32.83, 30.2 / 50.7 | 30.32 | 30.78 | 44.37 | 63.25% | 72.00% |
| Qwen3-14B-FP8, zero-shot | 43.54, 42.2 / 50.0 | 37.87 | 41.23 | 53.69 | 50.75% | 65.89% |
| Track A: SFT | 55.49, 58.0 / 47.3 | 51.50 | 55.51 | 89.20 | 6.58% | 20.42% |
| Track B1: offline DPO+SFT | 55.24, 57.5 / 47.9 | 50.74 | 55.15 | 88.93 | 8.08% | 25.26% |
| Track C gate plus B1 | 54.96, 57.9 / 45.6 | 50.04 | 54.61 | 87.61 | 3.17% | 15.37% |
| **Track B2: on-policy DPO+SFT** | **57.83, 63.6 / 42.5** | **51.71** | **57.24** | **91.78** | **3.58%** | **14.11%** |
| Gate 0.21 plus B2 | 57.81, 63.6 / 42.4 | 51.74 | 57.33 | 91.23 | 3.25% | 13.05% |
| Gate 0.50 plus B2 | 57.37, 63.7 / 41.1 | 51.00 | 57.30 | 90.09 | 2.08% | 10.11% |

Track B2's high precision and lower recall show a deliberate trade-off. It often leaves difficult text alone instead of making a risky rewrite. This is useful for minimal editing, but it means the model misses some real errors.

### Confidence intervals

CoNLL-2014 scores used 1,000 essay-clustered bootstrap samples. The 95% interval for Track B2 was 55.1 to 60.6 on the American English slice. The interval for Track A was 52.8 to 58.2. The intervals overlap, so the result should not be described as proof of a large universal advantage.

The clean FPR for Track B2 was 3.58%, with a Wilson 95% interval of 2.67% to 4.79%. The full CoNLL score was 57.90 and the American English slice was 57.83. Full W&I and FCE PT-L1 scores were 52.19 and 58.73, compared with 51.71 and 57.24 on their American English slices.

The complete interval tables and per-source results are in `pareto_metrics.json`.

### Meaning and edit size

Track B2 had a mean token edit distance of 1.35 on the calque test, compared with 1.36 for the gold corrections. No clean-text output had an NLI contradiction score above 0.5. On CoNLL-2014, 0.61% had such a contradiction score.

The NLI result does not prove that meaning was always preserved. Examples 3, 5, and 16 below show real meaning changes that require human review.

### Clean-text audit

Track B2 changed 43 of 1,200 clean-test sentences.

- 31 changes corrected real source errors, such as `occured` to `occurred`, missing articles, or subject-verb agreement.
- 12 changes were unwanted or wrong. These included stylistic preferences, a false-friend over-correction, meaning changes, removal of intentional humor, and an incorrect repair.
- It changed 0 of 400 WikiText sentences.

The audited estimate of unwanted changes is therefore 12 out of 1,200, or about 1%. This estimate is specific to this test and should not replace testing on the target application.

## 8. Latency and cost

| System | P50 | P95 | Batched tokens/s | Estimated cost per 1M tokens |
|---|---:|---:|---:|---:|
| Qwen3-14B-FP8, zero-shot | 1,544.1 ms | 2,733.5 ms | 1,469 | $0.1486 |
| Qwen3-30B-A3B, zero-shot | 322.4 ms | 544.9 ms | 5,828 | $0.0375 |
| Track B2 without gate | 869.5 ms | 1,502.9 ms | 4,520 | $0.0483 |
| Gate 0.21 plus B2, 70% clean | 423.5 ms | 1,419.6 ms | Not measured as one batch | $0.0309 |
| Gate 0.50 plus B2, 50% clean | 19.48 ms | 1,353.1 ms | Not measured as one batch | $0.0263 |
| Gate 0.50 plus B2, 70% clean | 19.48 ms | 1,253.4 ms | Not measured as one batch | $0.0198 |
| Gate 0.50 plus B2, 95% clean | 19.48 ms | 988.7 ms | Not measured as one batch | $0.0113 |

The 30B model has a mixture-of-experts layout with only about 3B active parameters and used 4-bit weights. This explains why it was faster for one request than the dense BF16 4B model. Model size alone does not determine latency.

The gate adds about 19.5 ms to dirty requests. Its benefit depends on how much traffic is clean. It reduces median latency strongly when at least half of the requests are clean. P95 improves less because the slowest requests still reach the 4B model.

For comparison, a commercial API priced at $4 per million input tokens and $20 per million output tokens costs about $7.72 per million tokens at the observed input-output ratio. This is a list-price calculation, not an API benchmark.

## 9. Figures

The repository includes three figures:

1. `figures/pareto_f05_vs_fpr.png`: correction quality against clean FPR, including a zoomed view below 10%.
2. `figures/benchmark_f05_comparison.png`: F0.5 across all four correction benchmarks.
3. `figures/track_c_latency_vs_clean_share.png`: latency and cost as the clean-traffic share changes.

A Pareto comparison asks whether one system improves one objective without making another worse. In this project the objectives include correction quality, unwanted edits, latency, and cost. Track B2 improved correction quality and clean-text behavior together compared with Track A and B1.

## 10. Failure examples

Each example below comes from a saved model output. These cases define important limits on use.

### Unwanted changes to acceptable text

1. Valid use of `actually`

```text
Input: Magnetic north is actually in northern Canada, and that is where compasses point to.
Output: Magnetic north is currently in northern Canada, and that is where compasses point to.
```

The model applied the Portuguese false-friend rule where `actually` was already correct.

2. Acceptable use of `in the area of`

```text
Input: In the area of the single currency, again I feel this is inevitable.
Output: In the field of the single currency, again I feel this is inevitable.
```

The phrase was acceptable in this policy context. The calque rule was too broad.

3. Misread technical syntax

```text
Input: ...bullets were cast round lead balls.
Output: ...bullets were cast from lead balls.
```

`Round` described the balls. The model treated it as a broken preposition and changed the historical meaning.

4. Removed deliberate humor

```text
Input: ...make cactuses to prevent the prevention of desertification...
Output: ...make cactuses to prevent desertification...
```

The repetition was intentional. Minimal editing should not automatically remove humor or unusual style.

5. Destructive punctuation

```text
Input: ...eating among other people is a social activity.
Output: ...eating, among other people, is a social activity.
```

The commas changed a grammatical modifier into an awkward parenthetical phrase.

### Missed Portuguese-influenced errors

6. `The photofinish camera was focused in a point...` was copied. It should be `focused on a point`.

7. `Rowling finished to write Harry Potter...` was copied. It should be `finished writing`.

8. `...how much actually accomplish that task...` was copied. It should be `how many` because it refers to people.

9. `It is computer architecture designed...` was copied. This context required `a computer architecture`.

10. `...in the area of Science...` was copied. The intended natural phrase was `in the field of Science`.

### Partial or incorrect corrections

11. Partial phrase correction

```text
Input: Can you give a look in the pull request?
Reference: Can you take a look at the pull request?
Output: Can you take a look in the pull request?
```

The model fixed the verb but not the preposition.

12. `Let's meet in the day 15 at 10h.` became `Let's meet on the 15th at 10h.` The date improved, but `10h` should become `10 a.m.`

13. `I'm writing to inform that the deploy failed.` became `I'm writing to inform you that the deploy failed.` This fixed the grammar but kept a stiff register. The reference was `Quick update: the deploy failed.`

14. `...half of the world's population turns in to watch the World Cup.` became `...turns to watch...`. The needed correction was `tunes in`, not deletion of `in`.

15. `This is state that reports...` became `This is stated that reports...`. The model chose a verb form instead of adding the missing article.

### Technical meaning and difficult input

16. `...on the same clusters.` became `...on the same cluster.` This changed a distributed-systems claim.

17. `WOWII` became `WWII`. That is helpful in a history essay, but the same behavior could damage a product acronym or identifier.

18. `In the moment I visit the Secondary modern school.` became `I visit the Secondary modern school.` The model removed the time expression instead of repairing it.

19. In an all-caps sentence, `IT MAKES YOU MORE FAR FROM PEOPLE` became `IT MAKES YOU MORE ALONE FROM PEOPLE`. The output remained unnatural. Unusual formatting can reduce quality.

20. A 90-word run-on received spacing and one adjective correction, but several clause-level problems remained. Dense input can lead to partial correction.

### Gate failures and difficult syntax

21. Gate input: `All my parents came to the party.`

The ungated model changed `parents` to `relatives`. The fast gate classified the input as clean and skipped the correction.

22. Gate input: `...a sensible air flow meter.`

The ungated model changed `sensible` to `sensitive`. The fast gate skipped it. The lower, calibrated threshold caught this case.

23. Gate input: `Actually, the IAPT headquarters is located in Bratislava, Slovakia.`

The ungated model changed `Actually` to `Currently`. The fast gate skipped it.

24. `For an example, if exercising is helpful for family potential disease...` was copied. The sentence needed several corrections. The model preferred no edit to an uncertain structural rewrite.

25. `If certain disease genetic test is very accurate...` was copied. The tangled syntax exceeded what the minimal-edit model was willing to reconstruct.

The machine-readable file `failure_taxonomy.json` contains the suite names and source identifiers for these examples.

## 11. When not to use the model

1. Do not auto-apply edits to legal contracts, medical dosages, financial disclosures, or compliance text. Lock numbers, units, names, and technical identifiers, and require human review.
2. Do not use it without review for fiction, poetry, satire, jokes, or a deliberate personal style.
3. Do not expect complete correction of very broken prose or long sentences with many structural errors. Use a larger editor or a human for those cases.
4. Do not use the fast gate when false friends are important. The gate can miss a wrong word in an otherwise grammatical sentence.
5. Mask code, commands, URLs, identifiers, and other exact text before inference.
6. Do not ship this research checkpoint in a paid product without addressing its training-data licenses.

## 12. Reproduction and artifacts

The main pipeline is:

1. `01_prepare_corpora.py` downloads and filters corpora and creates evaluation sets.
2. `02_teacher_pilot.py` tests open teacher models.
3. `03_synthesize_data.py` creates synthetic examples and over-edited answers.
4. `04_filter_dataset.py` checks similarity, NLI, edit distance, and duplicates.
5. `05_train_track_a_sft.py` trains supervised LoRA weights.
6. `06_train_track_b_dpo.py` runs preference training with an SFT loss.
7. `06b_mine_onpolicy_dpo.py` collects Track A mistakes for Track B2.
8. `07_train_track_c_gate.py` trains the optional gate.
9. `08_run_inference_and_latency.py` generates predictions and measures latency.
10. `08b_score_nli_and_gate_gpu.py` scores NLI and applies the gate.
11. `09_evaluate_all.py` computes metrics, failures, and figures.

To regenerate only the plots from saved metrics:

```bash
python scripts/09_evaluate_all.py --out_dir reports/final --replot_only
```

A full reproduction requires the prepared data, model predictions, and GPU dependencies. The run scripts contain Colab paths and need path changes elsewhere. Raw restricted corpora are not redistributed in GitHub.

The best merged model and usage example are on Hugging Face. The source code has an Apache-2.0 license. The research weights retain the dataset restrictions described above.

## 13. Next work

- Rebuild the training data with commercially usable sources such as C4-200M before commercial release.
- Add clean hard negatives containing legitimate uses of `actually`, `in the area of`, and similar phrases.
- Have native American English reviewers verify the clean test set and the Portuguese calque test.
- Test FP8 or 4-bit serving and measure quality and latency again. Do not assume that quantization leaves the outputs unchanged.
- Add deterministic guards for numbers, units, code, names, and other protected tokens before considering product use.

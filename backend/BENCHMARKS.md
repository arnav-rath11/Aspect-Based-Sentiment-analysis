# Benchmarks (real, human-labelled data)

Reproduce:  `python scripts/get_benchmarks.py && python benchmark.py --data bench_data && python benchmark_overall.py`

None of this is phone-review data (the Amazon Unlocked Mobile file was not available when this was written),
so treat the numbers as evidence that the *methods* work, not as the accuracy you will see on phones.

## 1. Aspect polarity: SemEval-2014 Task 4 (given an aspect term, is its sentiment positive / neutral / negative?)

| Split | System | Accuracy | Macro-F1 |
|---|---|---|---|
| Laptops TEST (638) | VADER, whole sentence | 0.621 | 0.568 |
| | Original notebook rules | 0.629 | 0.583 |
| | **New engine** | **0.702** | **0.653** |
| Restaurants (3,608, never tuned on) | VADER, whole sentence | 0.651 | 0.543 |
| | Original notebook rules | 0.656 | 0.553 |
| | **New engine** | **0.680** | **0.585** |

Paired bootstrap, new engine minus original rules (accuracy):

| Split | Subset | Difference | 95% CI |
|---|---|---|---|
| Laptops TEST | all | +0.074 | [+0.045, +0.102] |
| Restaurants | all | +0.023 | [+0.011, +0.035] |
| Laptops TEST | clauses containing a negation word (n=106) | +0.057 | [-0.028, +0.132] |
| Restaurants | clauses containing a negation word (n=584) | +0.015 | [-0.022, +0.051] |

**The overall gain is statistically solid. The gain on negation clauses specifically is NOT proven**
(the intervals include zero). Absolute accuracy on negation clauses is only about 0.49.
A supervised neural model reaches roughly 0.75-0.80 on Laptops, so this is a lightweight, interpretable
system, not a state-of-the-art one.

## 2. Aspect confidence (is the polarity we output right?)

Calibrator = logistic regression on rule features, fit on Laptops TRAIN only.

| Evaluated on | Confidence | ECE (lower better) | AUROC |
|---|---|---|---|
| Laptops TEST | hand-set heuristic | 0.141 | 0.721 |
| | **learned + calibrated** | **0.090** | **0.748** |
| Restaurants | hand-set heuristic | 0.098 | 0.731 |
| | **learned + calibrated** | **0.044** | **0.782** |

Abstaining works: on Laptops TEST, accuracy is 0.702 overall, 0.853 on the 60% most confident, 0.918 on the
40% most confident. Restaurants: 0.680 -> 0.836 -> 0.901.

## 3. Overall (review-level) model: NLTK sentence_polarity, 10,662 sentences, mean of 3 splits

| Model | Accuracy | Accuracy on negation sentences | ECE raw -> calibrated |
|---|---|---|---|
| negators dropped (original setup) | 0.755 | 0.724 | 0.103 -> 0.026 |
| negators kept | 0.757 | 0.718 | 0.101 -> 0.023 |
| **kept + scope marking (current)** | **0.761** | **0.741** | 0.103 -> **0.017** |

Keeping negators alone did not help. Marking the words inside the negation scope (`not_good`) gave +1.7 points on
negation sentences. Temperature scaling clearly works (ECE 0.10 -> 0.02). Movie sentences, not phones.


## 4. Negation ablation (`python negation_ablation.py`)

Pooled SemEval-2014 mentions: 6,574 total, 1,154 whose clause contains a negation word.

| Variant | Accuracy, all | Accuracy, negation clauses |
|---|---|---|
| **Full engine (shipped)** | **0.674** | **0.529** |
| Negation OFF | 0.651 | 0.399 |
| Scope 1 / 2 / 3 / 6 / 8 tokens | 0.666 / 0.672 / 0.673 / 0.674 / 0.674 | 0.487 / 0.519 / 0.526 / 0.530 / 0.529 |
| Without the "did not work" verb rule | 0.668 | 0.510 |
| Without idioms / without scope barriers | 0.673 / 0.674 | 0.529 / 0.529 |
| Without the absence rule ("no DVD burner") | 0.673 | 0.526 |

Negation ON minus OFF: **+13.0 points on negation clauses (95% CI +10.0 to +15.9)** and +2.3 overall (CI +1.7 to +2.8).
Part of this data guided the design, so the figures are slightly optimistic.

What mattered: having negation at all, a scope of at least 2-3 tokens, and the negated-verb rule.
What did **not** matter (so we keep them only as safety nets): idioms, scope barriers, flip dampening.

### Things that were tried and did NOT help (kept off by default)

| Idea | Result |
|---|---|
| Implicit negators ("fails to", "lacks", "w/o", "no longer") | 0.529 -> 0.530 on negation clauses (no change) |
| Negative-prefix words (un-/in- + positive word) | no change, and produced a false positive ("unlike") |
| A learned polarity head on the rule features (instead of hand-set flips) | Laptops TEST 0.685 vs 0.699 for the rules |
| Stacking rule features with a bag-of-words classifier (2.3k training clauses) | 0.707 vs 0.699 (within noise) |

Conclusion: the remaining errors are mostly missing sentiment knowledge, not scope or flip logic.
Gains now need more labelled data in your domain or a pretrained language model.

## How the engine was developed (so you can judge the numbers)

* Rules, lexicon pruning and idioms were developed by error analysis on **Laptops TRAIN**.
* Laptops TEST was evaluated several times during development, so its numbers are slightly optimistic.
* Restaurants was never used for design decisions (but was printed alongside).
* Hu & Liu opinion lexicon (NLTK `opinion_lexicon`) and VADER supply the sentiment words.

## Not measured

* Implicit aspect detection on real phone reviews (needs ~300 hand-labelled clauses: `export_implicit_sheet`).
* Anything on the Amazon Unlocked Mobile dataset itself.

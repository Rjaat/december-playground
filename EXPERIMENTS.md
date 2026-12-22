# Experiment results

Current public best is 0.83697 from preliminary fold0 CatBoost/LightGBM blend, submission 59927540.

The seven-feature ablation reduced shallow LightGBM AUC by 0.000194 on fold0 and 0.000112 on fold1. Other feature folds are still running.

The five-fold spline additive model scored mean fold AUC 0.832330. On fold0, adding 10% spline reduced blend AUC from 0.836168 to 0.836070. Higher weights hurt more. Excluded from submissions.

These experiments do not show a path to top three yet. Complete CatBoost OOF results before choosing the next ensemble.

## Three-fold blend

The unchanged 75/25 blend beat shallow LightGBM on folds 0, 1 and 2, by 0.000657, 0.000476 and 0.000530 respectively. Averaged their test predictions and submitted as 59927949. Reproduce with python blend_folds.py, which uses paired completed folds only. Remaining folds were not available when this candidate was generated.

Three-fold submission 59927949 scored 0.83713 public, up 0.00016 from the single-fold blend.

## Kaggle GPU candidate

Launched https://www.kaggle.com/code/meraaz/december-attrition-gpu-cv with five paired stratified folds. CatBoost uses GPU training, depth 6, up to 3,000 rounds and early stopping. The shallow LightGBM control is unchanged. GPU algorithms and hyperparameters differ from the local CatBoost run, so compare validation predictions directly before accepting the candidate.

The notebook exports per-fold validation indices, probabilities and test predictions. Its default submission uses 75% CatBoost and 25% LightGBM averaged across five folds. This file is a candidate, not automatically submitted. No Kaggle AI credits are used. Build with python build_gpu.py.

The local process stopped before completing CatBoost folds 3 and 4. Added resume support that verifies cached validation indices before reusing predictions. Restarted the remaining folds. The separate GPU run remains a distinct candidate.

## Completed GPU comparison

All five local and GPU folds completed. A 25% GPU CatBoost / 56.25% CPU CatBoost / 18.75% shallow LightGBM blend scored pooled OOF AUC 0.836098, versus 0.836048 for the CPU blend. All five folds improved. This is a small validation gain with blend-selection bias. Full fold comparisons are in gpu-comparison.json.

Submitted as 59966554. Reproduce from downloaded GPU outputs and local fold predictions using python compare_gpu.py.

Submission 59966554 scored 0.83720 public, up 0.00007 from 0.83713.

## GPU regularization follow-up

Version 2 tests depth 4 CatBoost with learning rate 0.03 and up to 4,000 rounds against v1 depth 6. Same folds and shallow LightGBM control. Early stopping remains enabled. Multiple hyperparameters change, so this is a candidate comparison rather than an isolated depth ablation. Download into a separate output directory to preserve v1 predictions.

## Regularized candidate comparison

The GPU v2 candidate is still training. compare_regularized.py compares it against the exact five-fold blend that scored 0.83720, using matched held-out indices. It exports regularized-selected.csv after evaluating five weights. Run only after downloading all v2 outputs to outputs/gpu-v2. The selected weight is subject to validation selection bias. Do not infer a gain before inspecting the report.

Regularized GPU v2 contributed positively on all folds at 25% weight. Pooled OOF AUC 0.836132 vs 0.836098. A 50% weight scored marginally higher pooled AUC but hurt one fold, so selected 25%. Submitted this candidate for scoring.

Launched a separate five-fold GPU XGBoost benchmark using depth 4, early stopping and the same fold indices. Its complementary value remains unmeasured.

Regularized submission 59975103 scored 0.83722 public, up 0.00002. XGBoost preview is at https://www.kaggle.com/code/meraaz/december-attrition-xgboost-cv.

## XGBoost contribution

A 25% XGBoost addition improved all five folds and pooled OOF AUC from 0.836132 to 0.836221. Submitted as 59976647. The blend weight was chosen on these folds, so this remains subject to selection bias.

Launched XGBoost version 2 at depth 3, changing only depth relative to v1. Preserve v1 under outputs/xgb-v1 and download the next outputs separately before comparison.

Submission 59976647 scored 0.83733 public, up 0.00011 over 0.83722.

Depth3 XGBoost at 25% contribution improved all five folds, pooled OOF 0.836257. Submission 59977639 scored 0.83737, up 0.00004.

Next research inputs were downloaded under data/ (excluded from Git). Original dataset uditjain13/employee-attrition-and-hr-analytics-2026 is CC0. Public prediction bank georgymamarin/s6e12-oof-test-predictions-16-models-one-split is Apache-2.0. Its README reports a 16-model starter OOF near 0.837395 and public ensembles above our current score. These are author-reported results, not our results. Fold maps and provenance must be verified before blending with local predictions.

## Attributed public-stack reproduction

Reproduced the public stack133 test probabilities from Georgy Mamarin's Apache-2.0 dataset georgymamarin/s6e12-oof-test-predictions-16-models-one-split. Verified exact train/test ID coverage, unique IDs, finite values and probability ranges. Averaging sigmoid-transformed nested seed columns gives OOF AUC 0.837439. This is a reproduction of the author's released ensemble, not independent model training. Underlying base-model stopping/provenance has not been independently audited. Reproduce with public_stack.py using the Name That LLM environment (pandas, pyarrow, scipy, sklearn).

Submission 60022723 scored 0.83884 public. This is an attributed reproduction of the released stack. Our independently trained ensemble remains 0.83737.

## 2026-12-18 — Cross-bank blend

Adding our own ensemble to Georgy Mamarin's stack133 reduced AUC on every fold at every tested positive weight (5%, 10%, 20%, 30%, 50%). At 5% the pooled score fell from 0.837439 to 0.837434. Skipped submission. Run `python blend_public.py` with the local model caches.

To reproduce the next experiment, unpack [Georgy Mamarin's Apache-2.0 bank](https://www.kaggle.com/datasets/georgymamarin/s6e12-oof-test-predictions-16-models-one-split) in `data/public-bank` and [Dimitrios Tsiakoulias's CC0 bank](https://www.kaggle.com/datasets/dimitriostsiakoulias/s6e12-attrition-oof-test-predictions) (26 models) in `data/dt`. Run `python cross_bank.py` with competition CSVs in `data/`. We checked IDs, labels and the second bank's five folds against seed 42. We fit a regularized logistic regression to its standardized logits, refit on all out-of-fold rows for test inference and averaged its logit with stack133's logit.

| Second bank weight | Pooled validation AUC |
|---|---|
| 0% | 0.837439 |
| 25% | 0.837550 |
| 50% | 0.837606 |
| 75% | 0.837608 |
| 100% | 0.837556 |

The predefined 50% candidate improved all five folds. The 75% candidate trailed it on three folds. These comparisons reuse public out-of-fold predictions. Base training wasn't repeated inside each validation split, so the estimate may be optimistic.

Kaggle submission 60039685 scored 0.83884, tying 60022723 at displayed precision.

## 2026-12-18 — Part 4 stack

Download `part4_stack_p4_oof.csv` and `part4_submission_stack_p4.csv` from [goodpjw2008's CC0 series artifacts](https://www.kaggle.com/datasets/goodpjw2008/s6e12-attrition-series-artifacts) to `data/series/`. Run `python series_blend.py` after `python cross_bank.py`. This checks row IDs, the author's test SHA-256 and both published fold assignments. It excludes the separate public-score-fitted adjustment.

Two thirds Part 4 and one third cross-bank on the logit scale improved all five folds against the cross-bank baseline, from 0.837606 to 0.837784 pooled. Part 4 alone reached 0.837787. The blend led Part 4 alone on three folds, with no convincing overall advantage. These stacks can share base models and the same validation limitations apply.

Kaggle submission 60039761 scored 0.83886 public (+0.00002). This is a blend of public predictions. Our independently trained best remains 0.83737.

## 2026-12-18 (afternoon) — Super-bank evaluation (fresh workspace)

Rebuilt the workspace from scratch (fresh clone; ~2.3 GB of banks fetched:
dariushafshar 393-model super-bank, updated Mamarin 55-model, areebbb,
Tsiakoulias, goodpjw2008). The goodpjw2008 dataset was updated the same
morning; its part4 test file still matches the recorded SHA-256 exactly.

Baseline chain reproduced: cross_bank.py w=0.5 -> 0.837606, series_blend.py
w=2/3 -> 0.837784 pooled (matches the 0.83886-public submission).

super_blend.py (new) verifies the super-bank fold map equals
StratifiedKFold(5, seed 42) and reproduces the author's nested stack:
0.837836 pooled (README claims 0.837836; folds 0.837815 0.838247 0.836940
0.838612 0.837654). Banks.csv shows the super-bank already contains the
Tsiakoulias (26/26), Mamarin (51/55) and goodpjw2008 (34/35) members, so
our older blend is nearly a subset of it.

Logit-level blends of the current best with the stack: pooled rises
monotonically with weight (0.1 -> 0.837809 ... 0.5 -> 0.837867). At w=0.5
all five folds beat the current-best baseline, but folds 2 and 3 fall
marginally short of the stack alone (by 0.000028 / 0.000015), and the
weight was chosen on these same folds (selection bias; the repo caveat
about shared base models applies). Class agreement between the current
best and the stack-alone candidate is 99.63% (1103/299867 rows), so a
public-LB A/B would be nearly uninformative.

Decision: HOLD submission. Public LB is saturated at ~0.8388-0.8389 for
all candidates; daily slots are shared with the Name That LLM track.
Candidates on disk: outputs/super-only.csv (stack alone; beats the
current best pooled and on 4/5 folds) and, if desired, a w=0.5 blend
regenerated from super_blend.py outputs. Deadline 2026-12-31 leaves time
for a proper nested adds_anything evaluation and attribution writeup.

## December 19 — Equal blend tied on Kaggle

Submission 60124024 scored 0.83886, tying 60039761. Run `python half_super.py` after rebuilding cross-bank and downloading the December 17 [dariushafshar super-bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), see its README credits for the 32 underlying sources). We averaged its logits with the previous Part 4, Mamarin and Tsiakoulias blend. The script pins local file hashes. The stack arrays have no IDs, so alignment relies on documented CSV order, reproduced fold assignments and AUC.

Pooled AUC rose from 0.837784 to 0.837867 and all five folds improved against the incumbent. The blend trailed the standalone stack on two folds. We tested it because ROC AUC depends on ordering and the median absolute test rank shift was 651 places. The earlier grid selection and model overlap limit confidence. The nested test of additional independent features remains open.

## December 19 — Corrections to the equal blend

Download the [CC0 original HR dataset](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) to `data/original/`. Run `python hr_pairs.py` then `python extra_predictions.py` with the equal-blend inputs, the local fold caches used by compare_xgb_v2.py and Mamarin's lab parquet files. The second command also runs residual_check.py. Results are in outputs/extra-check.json. No original employee ID is used. None of the 5,000 original rows matched all 27 competition features.

We fixed the equal blend as the offset and fit one ridge-regularized Newton step on four folds at a time. Scaling used the same four folds. We averaged five corrections on test. The source features summarize frequency, missing combinations and smoothed attrition votes across individual fields and pairs.

| Input | Pooled AUC | Folds improved |
|---|---:|---:|
| Equal blend | 0.837867 | — |
| Original HR features | 0.837853 | 1 |
| Shuffled HR control | 0.837870 | 3 |
| Independent tree ensemble minus equal blend, log odds | 0.837873 | 5 |
| Mamarin generative transformers | 0.837867 | 4 |
| Mamarin original-neighbor model | 0.837872 | 4 |
| All 39 Mamarin lab columns | 0.837853 | 1 |

Only the local disagreement correction cleared all five folds. Its effective test slope on the logit difference was -0.04935, moving the median rank by 200 places. The gain is small relative to control variation. This screen reuses folds and cached out-of-fold scores and does not refit the underlying 393 models inside each fold.

Kaggle submission 60124142 scored 0.83887, up 0.00001 at displayed precision. Private improvement remains uncertain.

## December 19 — Ranking, synthetic feature patterns and neural interactions

The [Part 4 notebook](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83924) reports 0.83924. We did not use its leaderboard-fitted submission. The [adaptive rank experiment](https://www.kaggle.com/code/mzishran/employee-attrition-adaptive-gentf-rank-blend) motivated testing a normalized rank difference. No leaderboard scores enter the corrections.

Run `extra_predictions.py` first to rebuild `outputs/incumbent.npz`. The regenerated 60124142 CSV matches the submitted file byte for byte (SHA-256 c8ebddf3dec55429bf4a6cdaecb537f14a03ffdbfbad168f88c14a996477300a). Use the same environments as before, with pyarrow for rank_screen.py.

- `rank_screen.py` combines 10 sequence models in the previously credited Tsiakoulias bank. It computes normal scores separately on each fit and validation split and fits a single penalized correction on the fit split.
- `pair_surprise.py` measures how often each field value appears together with others relative to independent frequencies, excluding the current row. It uses unlabelled train and test counts.
- `value_offsets.py` estimates shrunken residual log-odds shifts per value on four folds at a time. Cached predictions can depend on labels in other folds. These tests are exploratory and a negative result is insufficient reason to reverse a correction.
- Run `python kaggle-interactions/interactions.py` with PyTorch (local version 2.16.0) or push the folder to Kaggle. The model learns embeddings of exact values and coarse numeric bins, sums pair products and uses a two-layer network. The vocabulary and numeric scales use all unlabelled rows. Four fixed snapshots per fold avoid choosing epochs on validation AUC. Put Kaggle output in `outputs/nn/`. Local CPU output goes to `outputs/nn-local/`. Rerun `rank_screen.py` to compare each available run.

| Correction | Pooled AUC | Folds improved |
|---|---:|---:|
| Reference 60124142 | 0.837872681 | — |
| Sequence ranks | 0.837872098 | 1 |
| Pair frequencies | 0.837857640 | 1 |
| Per-value offsets | 0.837704692 | 0 |
| Local neural interaction ranks | 0.837870911 | 0 |

The CPU model alone reached 0.830375 pooled. All four corrections missed the adoption threshold. No submission. The private [Kaggle GPU run](https://www.kaggle.com/code/meraaz/december-attrition-interactions) was queued at 17:26 UTC. Its execution cap is 1,800 seconds. Version 1 uses the same model and training schedule as the local port.

## December 19 — Completed GPU run and disagreement tests

[Private GPU version 1](https://www.kaggle.com/code/meraaz/december-attrition-interactions) completed. Its standalone pooled AUC was 0.830387705. We verified IDs and labels against the competition files and checked that the incumbent scores matched the submitted probabilities.

| Test | Pooled AUC | Folds beating 60124142 |
|---|---:|---:|
| Incumbent | 0.837872681 | — |
| GPU rank correction | 0.837872563 | 2 |
| Adjust stack weights by risk and disagreement | 0.837871210 | 4 |
| Include GPU rank difference in that adjustment | 0.837871878 | 2 |
| Double the existing tree correction | 0.837871678 | 2 |

Download the kernel output to `outputs/nn` and run `rank_screen.py`, `disagreement_gate.py` and `tree_strength.py` after the incumbent rebuild. The disagreement experiment uses a penalized update estimated separately on four folds for each held-out fold. The stack-only adjustment lost 0.00000724 on the fifth fold, outweighing four smaller gains. The tree test doubles the original fold-specific change in log odds from the equal blend. Repeated comparisons on cached predictions remain exploratory. No candidate met the submission rule.

## December 20 — Class-conditional generative transformer

[Version 1 on Kaggle](https://www.kaggle.com/code/meraaz/december-attrition-generative) uses only the competition CSVs. The class-conditional field likelihood idea follows the generative models described in [goodpjw2008's Part 4](https://www.kaggle.com/code/goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83924). Our implementation uses three causal blocks of width 96, separate output weights per field and a fixed column order. Income is split into hundreds and a remainder to keep each field within 352 categories. The vocabulary uses unlabelled train and test values. Each fold trains for 12 epochs on the other four splits. Inference evaluates both possible labels and subtracts retention log likelihood from attrition log likelihood. The model never sees the actual held-out label for inference.

Run `python test_generative.py` with PyTorch for full data coverage, likelihood sign and causal masking tests. Running `python kaggle-generative/generative.py` locally performs a small CPU smoke test only. For the full experiment use `kaggle kernels push -p kaggle-generative --accelerator NvidiaTeslaT4 -t 5400`. Download the completed job with `kaggle kernels output meraaz/december-attrition-generative -p outputs/generative`, then run `python evaluate_generative.py` with the 60124142 incumbent cache.

The preselected test is the same five-fold normalized rank correction as for the earlier neural model. Require positive pooled gain and an improvement in each fold before submission. The paired standard error treats predictions as fixed and does not capture training variation, overlapping folds or previous model selection. The public models in the incumbent were not refit within outer splits.

Kaggle finished version 1 in about 14 minutes. IDs, held-out labels, split assignments and finite scores passed verification. Standalone AUC was 0.832630578. The normalized rank correction scored 0.837870505 against 0.837872681 for 60124142, a difference of -0.000002175 (paired fixed-prediction SE 0.000000979). Only fold 0 improved. No submission. Full metrics are in `generative-v1.json`.

## December 20 — Random field order transformer

[Private Kaggle job](https://www.kaggle.com/code/meraaz/december-random-field-transformer) increases width from 96 to 128 and uses four attention heads. Each batch draws a random order. At each position the model receives the previous field's value token, the next field identity and the hypothesized class. It restores canonical order before applying field-specific output heads. Both hypotheses use identical permutations. For each fold and seed, four random permutations and their reversals give eight likelihood ratios per row. Average those scores, then average seeds 73 and 137 equally. The seeds run concurrently when two GPUs are available.

Run `python test_random_fields.py` for masking, causality and likelihood sign checks. The local `python kaggle-random/random_fields.py` smoke test uses two orders, one epoch and 2,000 training rows. For full training use `kaggle kernels push -p kaggle-random --accelerator NvidiaTeslaT4 -t 7200`. Retrieve both artifacts with `kaggle kernels output meraaz/december-random-field-transformer -p outputs/random` and run `python evaluate_random.py` against the incumbent cache. Only the two-seed mean enters the rank correction. Individual AUCs are diagnostic. Use the same five-fold criterion as version 1.

The CPU tests passed on forward, reverse and shuffled orders. The refactored evaluator reproduced generative-v1.json exactly and rejected reversed IDs.

Both seeds finished in about 21 minutes. Seed 73 scored 0.834160 and seed 137 scored 0.833950. Their mean scored 0.834847, up 0.002216 from the fixed-order model. The architecture, field order and seed count all changed, so the gain cannot be attributed to ordering alone. The fitted correction moved slightly away from the new model in all five splits. Pooled AUC rose from 0.837872681 to 0.837874372, an increase of 0.000001691 with paired fixed-prediction SE 0.000001487. Fold 0 lost 0.000001792. Four folds improved. No submission. See random-fields-v1.json.

## December 20 — Synthetic income matches

Run `python income_matches.py` with the original [CC0 HR data](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026) and incumbent cache. No exact match on all fields existed between the original and competition rows. Monthly income alone had a match for 98.18% of training rows and 98.13% of test rows. A shared income does not identify an employee or establish how the generator worked.

Across all HR matches we measured the number of matching rows, agreement on role and job context, exact and approximate numerical similarity, and their interactions with original attrition. A regularized correction fitted on four folds at a time reached 0.837863920 versus 0.837872681 for the incumbent. Only one fold gained. A control shuffling features within matching-count groups reached 0.837862062. No submission.

## December 20 — Nested stack and source overlap

Download the full December 17 release of [dariushafshar's S6E12 OOF Super-Bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), source authors and individual licenses in the bank's README and members.csv) to `data/full-bank/`. Run `python audit_overlap.py` with pyarrow and the previously credited Mamarin lab files. Of 39 lab models, 35 were included and four were represented by near-duplicates. The minimum correlation across train and test matches was 0.9999445. The 12 shuffled-label controls have no matching test predictions and were excluded from the blend.

Run `python nested_additions.py` with the 60124142 cache, the original tree fold caches and both random-field seeds. The script verifies the reviewed helper and manifest, all 786 prediction files, shared folds, released stack predictions and local row order. The bank's manifest lists 235 exact fold matches, four equivalent partitions and 154 assumed splits. Underlying models are cached. The nesting applies to the logistic stacker's regularization choice, not to the original model training.

For each independent addition we run the author's adds_anything function with the published nested baseline. We then replace only the bank half of 60124142 and retain its original correction to compare against the submitted model. This isolates the stack change. The two additions are tested separately and the folds have been reused across experiments.

| Addition | Bank AUC | Final blend AUC | Improved final folds |
|---|---:|---:|---:|
| None | 0.837836412 | 0.837872681 | — |
| Local tree ensemble | 0.837836845 | 0.837872836 | 4/5 |
| Two-seed random field model | 0.837835301 | 0.837872197 | 1/5 |

Both bank comparisons were ties under the source evaluator. Neither improved every final fold. Retain 60124142 and skip submission. See nested-audit.json for the exact metrics and overlap checks.

## December 20 — Hybrid generative and supervised training

The updated [Part 4 artifacts](https://www.kaggle.com/datasets/goodpjw2008/s6e12-attrition-series-artifacts) describe a 0.83928 result using a rank adjustment fitted to 53 public scores. [Dual-scale rank fusion](https://www.kaggle.com/code/mikeyu2026/s6e12-breaking-into-top-15-lb-0-83926) also uses displayed scores as inputs. We excluded these adjustments because the test-only rankings cannot be checked against the five training folds. The hybrid training experiment builds on the earlier random-field model and the hybrid objective described in [Dimitrios Tsiakoulias's prediction bank](https://www.kaggle.com/datasets/dimitriostsiakoulias/s6e12-attrition-oof-test-predictions). No external predictions enter the neural training.

[Private GPU run](https://www.kaggle.com/code/meraaz/december-hybrid-field-transformer) used the same two seeds, folds and order schedule as the randomized model. During epochs 11 and 12, score each training row under both labels and add 0.25 times binary cross entropy to the mean observed-class field loss. The classification logit is the likelihood ratio in log space plus training-fold prior log odds. The prior is constant within each fold and excluded from inference scores.

Run `python test_hybrid.py` to check loss and gradients. Local execution of `python kaggle-hybrid/hybrid.py` runs two epochs on a small sample. Full run commands are `kaggle kernels push -p kaggle-hybrid --accelerator NvidiaTeslaT4 -t 7200`, then `kaggle kernels output meraaz/december-hybrid-field-transformer -p outputs/hybrid` and `python evaluate_hybrid.py`. Keep the previous random-field outputs in outputs/random and the incumbent cache. Comparing the previous model with itself returned zero rank changes on every fold.

Standalone AUC improved on five folds from 0.834846582 to 0.835560671. Direct rank correction of 60124142 reached 0.837873891 vs 0.837872681, winning four folds. The gain of 0.000001211 was smaller than the paired fixed-prediction SE of 0.000001553. Using only the ranking difference between the two transformer versions scored 0.837872185 and helped two folds. No submission. See hybrid-v1.json for fold results.

## December 20 — Employee subgroup specialists

The [Kaggle leaderboard](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) CSV downloaded December 20 around 10:30 UTC placed meraaz at 481 of 2,307 with 0.83887. Tenth was 0.83942 and third was 0.84164.

Run `python specialists.py` with LightGBM and the incumbent cache. Each fold starts with 420 shared trees. Each row then gets 100 refinement trees, either global or specific to work mode, job level (1–2, 3, 4–5) or burnout (below 3, 3 to less than 5, at least 5). The refinements use the training margin as a fixed offset. Each group's trees see only that group's training rows. The specialist average uses equal weights on the three refined logits. The model families have the same number of trees per prediction but different total parameter counts. Change the cache directory when changing the model.

| Standalone model | Pooled AUC |
|---|---:|
| Shared base | 0.835424 |
| Shared refinement | 0.835465 |
| Work mode | 0.835475 |
| Job level | 0.835455 |
| Burnout | 0.835592 |
| Specialist average | 0.835567 |

The average beat the shared refinement in every fold. Applied to the full ensemble it scored 0.837871989 versus 0.837872681, improving two folds. A correction based solely on the change from shared to specialist ranks improved one fold.

Burnout was an exploratory follow-up selected after inspecting standalone folds. Run `python group_weights.py` after generating specialist, hybrid transformer and super-bank predictions. Ridge adjustments to the incumbent use rank differences from the burnout model, hybrid transformer and 393-model stack. Shared weights scored 0.837873025. Separate weights by burnout scored 0.837873235 but lost 0.000003153 on fold 0. No submission. Results in specialists-v1.json reuse validation folds and public model outputs.

## December 20 — Short field sequences and GIRAFFE v5

The [Kaggle leaderboard](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) at about 15:39 UTC showed 487 of 2,338 for meraaz (0.83887). Tenth was 0.83943 and third was 0.84164.

Run `python field_context.py` with the incumbent cache. It fits separate frequency tables by class on four folds and scores the fifth by the difference in log likelihood. Fields with more than 25 distinct values use up to twelve quantile bins computed on unlabelled train and test rows. Each longer context shrinks toward the shorter one with 100 pseudo-observations. Average forward and reverse orders of both the CSV fields and a work-related grouping. Four tiny-array checks covered marginal likelihoods, short prefixes, label sign and held-out label independence. Use a new cache prefix when changing the model.

Standalone AUC fell from 0.823578 for single fields to 0.822822 for pairs, 0.821524 for triples and 0.815254 for quadruples. The average of triples and quadruples as a correction gave 0.837869877 (one fold improved). The ranking change relative to pairs gave 0.837871704 (two folds improved).

Download [Sofiya Maslennikova's GIRAFFE bank](https://www.kaggle.com/datasets/superduperspacezebra/s6e12-giraffe-pure-oof-bank) (CC0, December 20 snapshot) into data/giraffe20. Run `python giraffe_update.py` then `python replace_giraffe.py` with the full [dariushafshar prediction bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) (CC BY 4.0, original authors listed in members.csv) installed as documented above.

We verified the ID and five-fold map, hashes and v5 fold AUCs. Test arrays rely on documented CSV order. The new nine-family predictions reached 0.837504 versus 0.837370 for v4. The direct rank correction scored 0.837871555, losing all five folds. The ranking change from v4 to v5 scored 0.837873129, winning four. This motivated an exploratory swap inside the 393-member bank. Refit its logistic weights using the same nested selection protocol and replace the 50% component while holding the prior tree correction fixed. Base models and splits are reused, so the estimates are exploratory.

The refitted stack rose from 0.837836412 to 0.837845644. Final validation AUC reached 0.837888133 versus 0.837872681. All five changes were positive, though fold 3 contributed most of the improvement and selected C=0.03 instead of 0.003. The gain cannot be attributed to the new column alone. Kaggle accepted all 299,867 predictions as submission 60173288.

Submission 60173288 scored 0.83886 public, 0.00001 below the best. Keep 60124142 as the benchmark. See giraffe-comparison.json for exact metrics.

## December 21 — GIRAFFE transfer and v6 comparison

Source: [Sofiya Maslennikova's CC0 GIRAFFE release](https://www.kaggle.com/datasets/superduperspacezebra/s6e12-giraffe-pure-oof-bank). The release describes pretraining on all unlabelled competition features. The checkpoint contains weights without the exact 43-token mapping or ordering recipe. We could not verify that mapping from the released [v3](https://www.kaggle.com/code/superduperspacezebra/s6e12-giraffe-v3-0-83726-field-llr-halnet) or [v6](https://www.kaggle.com/code/superduperspacezebra/s6e12-giraffe-v6-manifold-knn-moe-0-83752) notebooks.

[Our private GPU experiment](https://www.kaggle.com/code/meraaz/december-giraffe-transfer) transfers the QKV, projection and two feedforward matrices from each of blocks 1, 3 and 5. It uses a new field vocabulary, bidirectional attention, a gated feedforward network and a pooled classifier with a linear term. It omits the original position-specific mixers, tokenizer, adaptive conditioning and output head. This is partial weight transfer. The control has the same architecture and training schedule with random initialization. Both optimize binary cross entropy plus 0.2 times logistic loss on opposite-class pairs. The train and test vocabulary uses no labels.

Place the original checkpoint under data/giraffe20. Run `python test_transfer.py` and `python kaggle-transfer/transfer.py` locally for the gradient tests and two 1,000-row smoke runs. The test verifies all 12 transferred matrices and identical initialization elsewhere. Full training uses `kaggle kernels push -p kaggle-transfer --accelerator NvidiaTeslaT4 -t 7200`. Download with `kaggle kernels output meraaz/december-giraffe-transfer -p outputs/transfer`, then run `python evaluate_transfer.py` with the incumbent cache. Compare direct rank correction and the difference from the matched control.

Separately, unpack the updated bank's v6 files in data/giraffe21 and run `python giraffe_v6.py` with the prior v5 files in data/giraffe20. Hashes, ID map and published fold AUCs passed. Test order relies on the source documentation. Standalone v6 reached 0.837521528. Direct correction helped one fold. The v6 minus v5 rank correction helped all five folds but gained only 0.000000258 pooled over the incumbent. Median absolute test rank movement was three places. See giraffe-v6.json.

Run `python replace_giraffe.py --v6` to replace the v4 column with v6 and repeat the December 20 refit. Stack AUC reached 0.837850689. Final validation AUC reached 0.837890238. All five folds improved against 60124142, with most of the gain in fold 3, where the regularization changed. Median absolute ranking movement was 104 places. Submission 60180604 scored 0.83886, tied with the v5 refit and 0.00001 below the public best. See giraffe-v6-refit.json. The smaller v6 minus v5 correction was not submitted.

The GPU run from commit af8355f took about 24 minutes. After verifying IDs, labels and fold alignment, the partial transfer scored 0.773698 versus 0.832105 for the control. It lost every fold. Direct correction and the transfer versus control ranking change both reduced pooled AUC. This test evaluates our partial transfer architecture only. The v1 GPU logs warned that scheduler steps preceded some optimizer steps, consistent with skipped mixed-precision updates. Their count was not recorded. Subsequent code guards scheduler steps and counts skips. The new code passed both CPU smoke runs, which do not exercise CUDA loss scaling. No GPU rerun is included.

An exploratory standalone check of the control as a correction won all five folds but gained only 0.000000663, below the paired fixed-prediction SE of 0.000000884. Neither classifier was submitted. See transfer-v1.json.

## December 22 — New public models and prize audit

Kaggle's [leaderboard](https://www.kaggle.com/competitions/playground-series-s6e12/leaderboard) at about 13:17 UTC placed meraaz at 536 of 2,539 with 0.83887. Tenth was 0.84007, third 0.84277 and first 0.84510. See [final selection](FINAL_SELECTION.md) for the private ranking and award rules. The 60124142 local CSV checksum matched its original record.

Download [next2060's Apache 2.0 release](https://www.kaggle.com/datasets/next2060/s6e12-oof-judge) dated December 21 to data/next22, then run `python next_bank.py` with the incumbent cache. The script checks both file hashes, IDs, folds, ranges and the published fixed-order AUC. The five models include a rank average and four probability columns, so normalize each by rank. The fixed-order model alone scored 0.837350. Its correction reached 0.837872246. The five-column correction scored 0.837875604 versus 0.837872681 for 60124142. GPT-2 had a positive coefficient on every fold. Exploratory checks of GPT-2 and its difference from its peers reached 0.837872052 and 0.837876320. All four corrections helped just three folds. Repeating the screen reproduced next22-screen.json.

Run `python replace_giraffe.py --next22` to retain all 393 original columns from [dariushafshar's bank](https://www.kaggle.com/datasets/dariushafshar/s6e12-oof-super-bank) (CC BY 4.0, individual credits in members.csv) and add five normalized columns. Refit the logistic stack with nested regularization selection. The candidate replaces only the 50% bank component in 60124142. As before, cached inputs can overlap and this comparison reuses validation folds.

The 398-model refit reached 0.837876308 and improved four folds. Adding `--v6` to the same command also replaces the original v4 member with [GIRAFFE v6](https://www.kaggle.com/datasets/superduperspacezebra/s6e12-giraffe-pure-oof-bank) (CC0, superduperspacezebra). This combination reached 0.837916425 versus 0.837872681 for 60124142. All five gains were positive. Two folds with changes in the chosen regularization contributed most of the improvement. This is an exploratory follow-up. The 299,867 rows passed schema, ID and range checks. Kaggle accepted submission 60279450.

Submission 60279450 scored 0.83887 public, matching 60124142 at displayed precision. The refreshed leaderboard showed 531 of 2,541. Their test ranks correlate at 0.99999045 with a median absolute shift of 218 places. No final selection changed.

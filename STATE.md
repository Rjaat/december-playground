# STATE — December Attrition (Kaggle Playground S6E12)

> **Protocol:** read this file, do the first unchecked item under *Plan*, then
> update this file + `EXPERIMENTS.md` and commit. Resume from any machine via
> *Rebuild on a fresh machine* below.

**Last updated:** 2026-12-22 (award rules verified, public best 0.83887)
**Competition:** https://www.kaggle.com/competitions/playground-series-s6e12
(Predicting Employee Attrition) · target `attrition` · metric **ROC-AUC**
**Deadline: 2026-12-31 23:59** · Playground (swag) · 2,541 teams · rank 531 (Dec 22 snapshot)
See [award rules and selection checklist](FINAL_SELECTION.md). No final selections changed by the December 22 audit.

## Standing (public LB)

| Submission | Date | What | Public AUC |
|---|---|---|---|
| 59927540 | Dec 15 | first LGB/CatBoost blend | 0.83697 |
| 59975103 | Dec 16 | regularized GPU v2 CatBoost 25% | 0.83722 |
| 59976647 | Dec 16 | + XGBoost v1 25% | 0.83733 |
| 59977639 | Dec 16 | depth3 XGBoost v2 25% — **best independent** | **0.83737** |
| 60022723 | Dec 17 | Mamarin stack133 attributed reproduction | 0.83884 |
| 60039685 | Dec 18 | + Tsiakoulias cross-bank 50% | 0.83884 |
| **60039761** | Dec 18 03:01 | **2/3 goodpjw2008 Part4 + 1/3 cross-bank** | **0.83886** |
| 60124024 | Dec 19 16:52 UTC | 50% prior best + 50% 393-model stack | **0.83886** |

| **60124142** | Dec 19 16:57 UTC | **Local tree disagreement correction** | **0.83887** |
| 60173288 | Dec 20 15:43 UTC | GIRAFFE v5 nested replacement | 0.83886 |
| 60180604 | Dec 20 19:12 UTC | GIRAFFE v6 nested replacement | 0.83886 |
| 60279450 | Dec 22 13:56 UTC | next2060 and GIRAFFE v6 refit | 0.83887 |

## Verified local numbers (Dec 18 afternoon, fresh workspace)

- Baseline chain reproduced exactly: `cross_bank.py` w=0.5 → **0.837606**;
  `series_blend.py` w=2/3 → **0.837784** pooled (= the 0.83886 submission).
- goodpjw2008 dataset was updated Dec 18 morning; `part4_submission_stack_p4.csv`
  **SHA-256 unchanged**: `8e116baa232b985f9f219f8b2d82e5ce663006fb7854a0f80eafd783b4c6cc7f`
  (verified in `series_blend.py`; re-verify after any dataset re-download).
- Super-bank (dariushafshar, **393 models**, CC-BY-4.0, built 2026-12-17 16:30):
  fold map verified equal to `StratifiedKFold(5, shuffle, seed=42)`; author's
  nested stack reproduces at **0.837836** pooled (README claim: 0.837836;
  folds 0.837815 0.838247 0.836940 0.838612 0.837654).
- `super_blend.py` logit blends (baseline ↔ stack): pooled rises monotonically
  with weight — 0.1→0.837809, 0.2→0.837830, 0.25→0.837839, 1/3→0.837852,
  **0.5→0.837867**. At w=0.5 all five folds beat the current best (adoption
  rule met) but folds 2/3 fall ~0.00003/0.000015 short of the stack alone,
  and the weight was grid-chosen on these folds (selection-bias caveat).
- Class agreement current-best vs stack-alone: **99.63%** (1,103/299,867 rows)
  → public-LB A/B between candidates is nearly uninformative; the family sits
  ~0.001 above OOF on the board, so expect ~0.8388–0.8389 public.

## Key structural insight

`data/super-bank/banks.csv`: the super-bank **already contains** our current
blend's raw ingredients — Tsiakoulias 26/26, Mamarin 51/55 (updated dataset),
goodpjw2008 34/35 — plus ~280 more from 32 banks. But it deliberately
**excludes level-2 stacks** ("not base models and can leak"), so our Part4
stack-weighting and the cross-fitted Tsiakoulias logistic are structurally
distinct — which is why baseline+stack blending still gains.

## Plan

- [x] December 22. Verified prize rules and submitted the 398-model v6 refit. Both 60124142 and 60279450 scored 0.83887 at displayed precision.

- [x] December 21. Partial transfer lost all five folds against scratch. Scratch correction gained less than its paired SE. Held both candidates. See transfer-v1.json and the scheduler caveat in EXPERIMENTS.md.
- [x] December 21. GIRAFFE v6 nested replacement scored 0.83886. Keep 60124142.

- [x] December 20. Tested short field sequences and GIRAFFE v5. Replacing v4 in the stack improved all five validation folds but scored 0.83886 public. Keep submission 60124142.

- [x] December 20. Group-specific refinements beat the shared model on all five folds. No full ensemble candidate cleared every fold. Keep 60124142.

- [x] December 20. Hybrid transformer improved standalone AUC on all folds to 0.835561. Direct correction won 4/5, contrast 2/5. No submission. Retain 60124142.

- [x] December 20. Both randomized seeds completed and evaluated. Standalone AUC 0.834847. The correction helped 4/5 folds, pooled 0.837874372. No submission.

- [x] December 20. Class-conditional transformer v1 completed. Standalone AUC 0.832631. Rank correction improved one fold and reduced pooled AUC. No submission.

December 19, 17:26 UTC. The sequence ranks, pair frequencies, per-value shifts and local neural corrections failed the five-fold check. Best remains 60124142. No new competition submission. Three slots last reported.

- [x] December 19, 18:17 UTC. GPU v1 completed and predictions were verified. The rank correction, both disagreement tests and doubled tree correction failed to improve pooled AUC. No submission. See EXPERIMENTS.md.

The latest screen used a fixed offset and held-out corrections (see EXPERIMENTS.md). The nested comparison below is complete. Run `python hr_pairs.py` then `python extra_predictions.py` to reproduce the new best with local fold caches. Compare future candidates against the corrected scores.

- [x] December 20. Nested tests of local trees and random-field transformers produced ties. Mamarin lab overlap audit found 35 included and four near-duplicate models. Income-match features lost on four folds. Retain 60124142.
- [x] **Build the equal composite** via `half_super.py` (0.837867 OOF). Original plan — front-runner: ½ baseline + ½ super-bank
      (regenerate via `super_blend.py`, or whatever `adds_anything` validates).
      Save the submission CSV under `outputs/` and record OOF in EXPERIMENTS.md.
- [x] **Submitted 60124024 on Dec 19** (never last-hour) with attribution in the
      description: credit dariushafshar (CC-BY-4.0) + source-bank authors per
      the super-bank README credits table (Mamarin, superduperspacezebra,
      goodpjw2008, monya1, amanatar, areebbb, Tsiakoulias, …).
- [x] Keep the 0.83886 submission banked until the replacement reads ≥ it on
      public (or OOF-justified with documented caveat).

## Decision rules (repo culture — do not relax)

1. Adopt a candidate only if it improves **all five folds** vs the incumbent.
2. Coarse weights only (round numbers); document any grid selection bias.
3. **No public-score fitting** — never tune to the public LB.
4. Verify IDs, labels, fold maps, licenses and SHA-256 **before** blending any
   external artifact; attribute sources in EXPERIMENTS.md and submissions.
5. Banks may share base models — treat pooled gains <0.0005 as optimistic.

## Rebuild on a fresh machine

```bash
git clone https://github.com/Rjaat/december-playground.git && cd december-playground
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # or requirements.lock for the frozen Dec-4 env
# Kaggle CLI must be authenticated (~/.kaggle/kaggle.json) and the account entered in S6E12
./fetch-data.sh 2>&1 | tee ~/december-fetch.log        # ~2.3 GB into data/ (gitignored)
# verify integrity + reproduce the incumbent chain:
sha256sum data/series/part4_submission_stack_p4.csv    # expect 8e116baa...4c6cc7f
.venv/bin/python cross_bank.py && .venv/bin/python series_blend.py   # expect 0.837606 → 0.837784
.venv/bin/python super_blend.py                                       # expect stack 0.837836, w=0.5 → 0.837867
```

## Data & file map

| Path | What | Source |
|---|---|---|
| `data/train.csv`, `data/test.csv`, `data/sample_submission.csv` | competition rows (699,689 / 299,867) | `fetch-data.sh` |
| `data/super-bank/` | 393-model bank + `stack/` logits + `load_bank.py` | dariushafshar (CC-BY-4.0) |
| `data/public-bank/` | Mamarin stack133 + updated 55-model extras (`lab_*`, `controls_*`) | georgymamarin (Apache-2.0) |
| `data/dt/` | Tsiakoulias 26-member bank + `folds.npy` | dimitriostsiakoulias (CC0) |
| `data/series/` | goodpjw2008 Part4 stack + per-member npys | goodpjw2008 (CC0) |
| `data/areebbb/` | areebbb 21 own models | areebbb (CC0) |
| `outputs/cross-bank.npz`, `outputs/series-blend.csv` | incumbent chain artifacts (regenerable) | local |
| `outputs/super-only.csv`, `outputs/super-blend.json` | super-bank candidates (regenerable via `super_blend.py`) | local |

Scripts: `cross_bank.py` (Tsiakoulias×Mamarin cross-fit) → `series_blend.py`
(+Part4, incumbent) → `super_blend.py` (+393-stack, Dec 18) → `public_stack.py`,
`blend_public.py`, `train.py`, `improve.py`, `compare_*.py` (earlier tracks).
`data/` and `outputs/` are gitignored — everything regenerable from the steps above.

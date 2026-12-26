# Do press features anticipate the start of a blockade?

Short answer: **no, not better than Prophet.** On days that follow a quiet spell, where
persistence carries no information, the press models (C6, C7, B4) rank new blockade days
*worse* than Prophet (C1) at every horizon and in every subset tried. The overall advantage
of the press and lag models comes from days when a blockade is already under way.

## Setup

Re-scored the stored corrected walk-forward predictions (`results/predictions.csv.gz`,
origins 2022-08-22 to 2026-06-10). No model was refit. Code: `scripts/onset_analysis.py`.
Full tables: `onset_tables.md`, `onset_metrics.csv`, `onset_tests.csv`.

Recall that at origin `t` the last known target is day `t-1` and the forecast is for `t+h`.

* **Operational subset:** origins whose last k observed days (`t-k .. t-1`) had no blockade,
  k = 1, 3, 7. Known when the forecast is made. Every positive is a blockade that was not
  visible at the origin.
* **Strict onset subset:** target days `t+h` whose previous k days had no blockade.
  Positives are exact first days of a blockade spell. This uses days after the origin to
  select rows, so it is a diagnostic, not a usable rule.

Tests against C1: moving-block bootstrap of the AUC difference (blocks of 28 consecutive
origins, 2,000 draws, same draws for both models) and Diebold-Mariano on squared error.

## Main numbers

AUC, strict onset, k = 1 (about 818 target days, 164-165 onsets per horizon):

| Model | H+1 | H+2 | H+3 | H+4 | H+5 | H+6 | H+7 |
|---|---|---|---|---|---|---|---|
| C1 Prophet | **0.725** | **0.724** | 0.723 | **0.724** | **0.722** | **0.719** | **0.717** |
| B3 SARIMA | 0.722 | 0.722 | **0.725** | 0.722 | 0.719 | 0.716 | 0.714 |
| B4 lags + press + Prophet | 0.665 | 0.678 | 0.640 | 0.628 | 0.666 | 0.668 | 0.646 |
| C6 Prophet + embeddings | 0.659 | 0.636 | 0.637 | 0.637 | 0.656 | 0.656 | 0.625 |
| C3 embeddings only | 0.582 | 0.570 | 0.539 | 0.542 | 0.582 | 0.569 | 0.505 |
| L1 lags only | 0.554 | 0.538 | 0.551 | 0.555 | 0.575 | 0.591 | 0.561 |

C6 vs C1: AUC lower by 0.06 to 0.09, bootstrap p < 0.001 at all horizons; Brier worse,
DM p < 0.001 at all horizons.

AUC, operational, k = 1 (820 origins, 221-279 positives):

| Model | H+1 | H+2 | H+3 | H+4 | H+5 | H+6 | H+7 |
|---|---|---|---|---|---|---|---|
| C1 Prophet | **0.711** | **0.694** | **0.689** | **0.671** | **0.668** | **0.654** | **0.670** |
| B4 | 0.682 | 0.660 | 0.625 | 0.614 | 0.613 | 0.606 | 0.624 |
| C6 | 0.672 | 0.638 | 0.616 | 0.601 | 0.605 | 0.622 | 0.628 |

With k = 7 the samples shrink (233-234 rows, 39 strict onsets per horizon) and most
differences stop being significant, but the sign never changes: across 126 model-subset-
horizon comparisons of C6, C7 and B4 against C1, none has a higher AUC than Prophet.

## What it means

* The press signal is mostly a signal of blockades **already happening**. After a quiet
  spell, the tree models that use it are pulled toward "quiet" and lose ranking power.
* Embeddings alone (C3) carry a little information about onsets (AUC 0.58-0.63 at H+1),
  well below the calendar and trend that Prophet captures.
* B4 gets a lower Brier than C1 at H+1 in the strict k = 3 and k = 7 subsets because its lags
  push probabilities down in quiet periods (better calibration there), not because it ranks
  onsets better; its AUC is lower.
* For the paper: the claim "press anticipates the start of blockades" is not supported by
  these data. The honest framing is that press adds short-term information about ongoing
  conflict (B4 best at H+1 to H+3 overall), while the timing of new blockades is better
  captured by seasonality.

## Limits

* Weekly refits and the preprint's fixed XGBoost settings, as in the main run.
* Models were trained on all days, not on onsets; a model trained specifically for onsets
  could do better. That is a different experiment.
* The strict subset conditions on future days and is only a diagnostic.

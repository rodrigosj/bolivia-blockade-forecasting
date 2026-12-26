# Forecasting road blockades in Bolivia

Probabilistic 1- to 7-day-ahead forecasts of social-conflict road blockades on Bolivia's critical
routes, combining seasonality (Prophet) with daily signals from national press headlines
(volume, zero-shot blockade scores and multilingual sentence embeddings).

This repository is the cleaned-up, re-validated version of the code behind the preprint
*From Seasonality to Semantics: Benchmarking a Hybrid Probabilistic Forecasting System for
Roadblocks in Bolivia* (Vargas Sainz & Berón Curti, 2026,
[arXiv:2607.21785](https://arxiv.org/abs/2607.21785)). Re-running the evaluation without
look-ahead changes some of the preprint's conclusions; see [Results](#results).

**Main result, in one line:** the press-embedding hybrid (C6) is competitive with a correctly
aligned Prophet baseline and beats a naive 7-day rule at every horizon (Brier score,
Diebold-Mariano p < 0.05), but it does not beat Prophet.

> **Resumen en español** al final.

## Problem

Road blockades are a recurrent form of social protest in Bolivia, with large economic costs. The
target is binary and daily: was at least one social-conflict event active on a critical route
(1, 4, 5, 6, 7, 25) on day `t`? Blockades occur on 39% of days and are persistent: when there is
one today, there is very likely one tomorrow.

## Data

`data/processed/daily_features.csv.gz`: 2,127 days (2020-08-15 to 2026-06-11), one row per day.
Only daily aggregates are distributed: counts, zero-shot scores, the mean of the day's headline
embeddings and the target. No headline text, URLs or personal data. Every feature in row `t` was
published on day `t-1`. See the [data card](data/README.md).

The headline-level index behind this table (944,603 news items from 2008 to 2026, with links,
dates, zero-shot scores, sentiment, topics and 384-dimension headline embeddings, but no headline
text) is published separately under CC BY 4.0:
[Hugging Face](https://huggingface.co/datasets/rodrigosj/eju-tv-bolivia-news-index) ·
[Zenodo, DOI 10.5281/zenodo.25613562](https://doi.org/10.5281/zenodo.25613562).

The target comes from Bolivia's road administration (Administradora Boliviana de Carreteras, ABC)
through Mauricio Foronda's archive
[mauforonda/transitabilidad-bolivia](https://github.com/mauforonda/transitabilidad-bolivia), which
polls the ABC's road status system and keeps events after the ABC stops showing them. The archive
is released under CC BY 4.0 (data) and MIT (code), with quarterly versions on Zenodo
([DOI 10.5281/zenodo.25572829](https://doi.org/10.5281/zenodo.25572829)). This repository
includes only the derived daily 0/1 series (social-conflict events on the critical routes,
aggregated by day); the archive's raw records are not republished here. The ABC does not endorse and is not affiliated with this work.

## Method

| Name | Features | Model |
|---|---|---|
| C1 | Prophet forecast | Platt-calibrated Prophet |
| C2 | press volume | calibrated XGBoost |
| C3 | headline embeddings | calibrated XGBoost |
| C4 | volume + zero-shot + embeddings | calibrated XGBoost |
| C5 | volume + zero-shot + Prophet | calibrated XGBoost |
| C6 | volume + embeddings + Prophet | calibrated XGBoost |
| C7 | everything | calibrated XGBoost |
| B1 | C7 features | logistic regression |
| B2 | C7 features | LightGBM |
| B3 | target only | SARIMA(1,1,1)(1,1,1,7) |
| B4 | C7 features + target lags (1, 2, 3, 7 days) | XGBoost |
| L1 | target lags only | XGBoost |
| N1 | yesterday's state | naive |
| N2 | share of blockade days in the last 7 days | naive |

Each horizon `h` has its own model (direct multi-step).

## Validation

Expanding-window walk-forward. At origin `t` a model may use feature rows up to `t` (news up to
`t-1`) and targets up to `t-1`. Three problems of the preprint's scripts are fixed:

1. **Prophet feature.** The scripts used Prophet's *in-sample* fitted values as the feature for
   training rows and a genuine forecast for test rows, so the model was trained on a variable that
   had already seen the label and tested on a different one. C1's Platt calibration was also fitted
   on in-sample values. Here Prophet is refit on a rolling origin and every value, in training and
   in test, is a forecast made before its origin (`prophet_oos.py`).
2. **Hyperparameter tuning.** The benchmark grid search ran on a window that ended on the run date,
   overlapping the evaluation period. Here it uses only data before 2022-08-15 (`tuning.py`).
3. **Decision threshold.** The F1-optimal threshold (0.39 for C6 at H+1) was chosen on the same
   predictions it was evaluated on. Here the threshold at origin `t` is chosen on predictions whose
   outcome was already known at `t` (`thresholds.py`).

A fourth problem turned up during the review: **the preprint's B4 benchmark was not a model.** Its
test row lacked the Prophet column, the call raised, and an `except` branch returned the training
base rate, so B4 was a near-constant (AUC 0.45 to 0.47). It is fixed here.

A fifth one came out of the refit diagnostic: **the Prophet forecast was one day off at test
time.** For horizon `h` the scripts took the Prophet forecast for day `t+h-1` instead of `t+h`
(the forecast window started at the origin, not the day after it). This hit C1 directly, the
Prophet feature of C5-C7 and the benchmarks at test time, and SARIMA (B3). Re-fitting Prophet on
three origins reproduces the preprint's C1 values to the third decimal with the shifted day, and
not with the right one. Training rows were aligned correctly, so this was another train/test
mismatch.

Other choices, stated so they can be challenged:

- **Weekly refits.** Models and Prophet are refit every 7 days and used for the next 7 origins,
  instead of every day. This takes about 40 minutes on 4 cores instead of days. It is causal (a
  forecast never uses data after its origin) but uses slightly staler models. The frequency is
  `walkforward.refit_every_days` in the config. Its effect is measured separately below.
- **Evaluation period.** 2022-08-22 to 2026-06-10 (about 1,385 origins per horizon). The first two
  years are burn-in: one year before Prophet's first fit and one more so every model has at least
  365 training rows with an out-of-sample Prophet value. The preprint evaluated from 2021-08-15.
- **C2-C7 XGBoost settings** are the preprint's fixed values. They were not tuned on the evaluation
  period here, but they were settled over many script versions, so some selection on the full
  sample cannot be ruled out.
- Brier skill score uses the evaluation-period base rate as reference, as in the preprint.

`tests/test_no_lookahead.py` checks the guarantee directly: changing future targets or features
never changes a past forecast or a past threshold.

## Results

All numbers below compare models on exactly the same origins (2022-08-22 to 2026-06-10). Full
tables: `results/metrics.csv`, `results/diebold_mariano.csv`, `results/classification.csv` and
`results/comparison.md` (preprint vs corrected, same origins).

**AUC by horizon (corrected run)**

| Model | H+1 | H+2 | H+3 | H+4 | H+5 | H+6 | H+7 |
|---|---|---|---|---|---|---|---|
| B4 lags + press + Prophet | **0.742** | **0.706** | **0.675** | 0.659 | **0.661** | 0.650 | 0.634 |
| C7 full hybrid | 0.703 | 0.666 | 0.650 | 0.643 | 0.641 | 0.642 | 0.600 |
| C6 Prophet + embeddings | 0.697 | 0.670 | 0.645 | 0.655 | 0.637 | 0.640 | 0.611 |
| N2 last-7-days rate | 0.692 | 0.662 | 0.647 | 0.630 | 0.617 | 0.609 | 0.604 |
| L1 lags only | 0.687 | 0.635 | 0.620 | 0.623 | 0.617 | 0.622 | 0.589 |
| C1 Prophet | 0.668 | 0.663 | 0.660 | 0.658 | 0.656 | 0.653 | **0.651** |
| B3 SARIMA | 0.676 | 0.668 | 0.666 | **0.664** | 0.658 | **0.654** | 0.650 |

**Brier score (lower is better)**

| Model | H+1 | H+2 | H+3 | H+4 | H+5 | H+6 | H+7 |
|---|---|---|---|---|---|---|---|
| B4 | **0.202** | **0.214** | 0.227 | 0.231 | 0.232 | 0.236 | 0.240 |
| C7 | 0.219 | 0.228 | 0.231 | 0.230 | 0.230 | 0.231 | 0.239 |
| C6 | 0.220 | 0.226 | 0.231 | 0.229 | 0.230 | 0.232 | 0.238 |
| C1 | 0.223 | 0.224 | 0.225 | **0.225** | **0.226** | **0.227** | **0.227** |
| N2 | 0.235 | 0.252 | 0.261 | 0.271 | 0.279 | 0.283 | 0.286 |

What changes with respect to the preprint:

- **The hybrid does not get worse.** C6 and C7 have the same or slightly higher AUC than in the
  preprint on the same origins (C6 H+1: 0.697 vs 0.691).
- **Prophet gets much better once it is aligned and calibrated out of sample.** C1's Brier score drops from
  0.245-0.256 to 0.223-0.227. As a result **C6 no longer beats C1**: the Diebold-Mariano test is
  not significant at H+1 to H+6, and at H+7 C1 is significantly better (p = 0.02). On the
  preprint's own predictions, restricted to these origins, C6 beats C1 at every horizon
  (p < 0.01). The preprint's central claim came from a handicapped baseline, mostly because of the
  off-by-one bug described above.
- **Short-term persistence is the strongest signal.** B4 (the fixed lag benchmark) is the best model
  at H+1 to H+3. Press and Prophet features add to target lags only at H+1 and H+2 (B4 vs L1,
  p = 0.008); from H+3 on they add nothing detectable. C7 is never significantly better than lags
  alone (L1).
- **The hybrid does beat a naive rule.** C6 has a lower Brier score than the last-7-days rate (N2)
  at every horizon (p < 0.05).
- **Binary alerts add little.** With thresholds chosen only from past outcomes, the best F1 is
  0.60-0.62 at H+1 and 0.57-0.60 after that. Flagging every day as a blockade gives 0.58.

## How much comes from each change

`scripts/diagnose_prophet_feature.py` re-runs C1, C6 and C7 with weekly refits and the
preprint's in-sample Prophet feature, so each change can be looked at on its own
(`results/diagnostic_summary.md`). For C1 the preprint's daily-refit predictions can also be
re-aligned by one day, which removes only the off-by-one bug. C1 at H+1, same 1,388 origins:

| Protocol | AUC | Brier |
|---|---|---|
| Preprint (daily refit, off by one day, in-sample calibration) | 0.635 | 0.245 |
| Preprint re-aligned (daily refit, in-sample calibration) | 0.687 | 0.224 |
| Weekly refit, in-sample calibration | 0.669 | 0.232 |
| Weekly refit, out-of-sample calibration (corrected run) | 0.668 | 0.223 |

The same pattern holds at H+2 to H+6. So:

- The off-by-one bug was most of the reason Prophet looked weak in the preprint (+0.05 AUC once fixed).
- Weekly refits cost Prophet about 0.01-0.02 AUC compared with daily refits. If anything this
  favours the hybrid in the corrected comparison, so the weekly schedule is not what removes
  C6's advantage over C1: with daily refits C1 would likely be stronger still.
- Out-of-sample calibration does not change C1's ranking ability but improves its Brier score.
- For C6 and C7, weekly refits with the in-sample feature give about the same AUC as the
  preprint at H+1 (0.695 vs 0.691). With that feature C6 still beats C1 at H+1 and H+2
  (p < 0.01) but not after. With the out-of-sample feature the H+1-H+2 advantage also goes away.

A full daily-refit run is possible by setting `walkforward.refit_every_days: 1` and
`prophet.refit_every_days: 1`; expect it to take days on a laptop.


## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                   # under a minute, includes a Prophet causality test
blockade-forecast run --config configs/default.yaml        # about 40 minutes on 4 cores
python scripts/compare_with_paper.py        # needs results/original_v17_predictions.csv.gz (included)
python scripts/diagnose_prophet_feature.py  # optional (~20 min), isolates the refit-frequency effect
python scripts/summarize_diagnostic.py
```

Outputs go to `results/`. All settings are in `configs/default.yaml`.

## Layout

```
configs/default.yaml        every setting that changes results
data/processed/             daily feature table + data card
src/blockade_forecast/
  data.py                   loading and schema checks
  features.py               headlines -> daily table (documents how the table was built)
  prophet_oos.py            rolling-origin Prophet forecasts
  models.py                 C1-C7, benchmarks, baselines
  walkforward.py            walk-forward engine, naive baselines, SARIMA
  tuning.py                 benchmark tuning on pre-evaluation data
  thresholds.py             thresholds from resolved outcomes only
  metrics.py                AUC, Brier, AP, F1, Diebold-Mariano
  pipeline.py, cli.py       end-to-end run
notebooks/                  demo only: plots from results/ (pip install -e ".[notebooks]")
scripts/                    export the preprint's results, comparison, diagnostic
tests/                      look-ahead, metrics, data and feature tests
results/                    predictions and metric tables from the default config
```

## Citation

```bibtex
@misc{vargassainz2026blockades,
  title  = {From Seasonality to Semantics: Benchmarking a Hybrid Probabilistic Forecasting
            System for Roadblocks in Bolivia},
  author = {Vargas Sainz, Rodrigo and Ber{\'o}n Curti, Christian},
  year   = {2026},
  eprint = {2607.21785},
  archivePrefix = {arXiv}
}

@dataset{vargassainz2026ejuindex,
  title  = {eju.tv Bolivian News Index, 2008--2026: metadata, derived scores and headline embeddings},
  author = {Vargas Sainz, Rodrigo},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25613562}
}

@dataset{foronda2026transitabilidad,
  title  = {Transitabilidad en carreteras de Bolivia},
  author = {Foronda, Mauricio},
  year   = {2026},
  publisher = {Zenodo},
  doi    = {10.5281/zenodo.25572829}
}
```

## Acknowledgements

Thanks to Mauricio Foronda for the road-events archive that the target is built from.

## License

Code: MIT (see `LICENSE`). Data in `data/processed/` and the news index: CC BY 4.0, see the
data card.

---

## Resumen en español

**Resultado principal:** el híbrido con embeddings de prensa (C6) compite con un Prophet bien
alineado y le gana a una regla ingenua de 7 días en todos los horizontes, pero no supera a Prophet.

Pronóstico probabilístico, a 1-7 días, de bloqueos por conflicto social en las rutas críticas de
Bolivia, con estacionalidad (Prophet) y señales diarias de titulares de prensa. Es la versión
ordenada y revalidada del código del preprint arXiv:2607.21785. El índice de noticias está
publicado en Zenodo (DOI 10.5281/zenodo.25613562) y Hugging Face. La variable objetivo se construye
con el archivo de eventos de la ABC de Mauricio Foronda (mauforonda/transitabilidad-bolivia, CC BY 4.0, DOI 10.5281/zenodo.25572829); aquí
solo va la serie diaria derivada, no los registros crudos.

Se corrigieron tres fugas de información de los scripts originales: (1) la variable de Prophet se
calculaba dentro de muestra en entrenamiento y como pronóstico en prueba; ahora siempre es un
pronóstico hecho antes del origen; (2) la búsqueda de hiperparámetros de los benchmarks se solapaba
con el período de evaluación; ahora usa solo datos previos a 2022-08-15; (3) el umbral de F1 se
elegía sobre el mismo conjunto evaluado; ahora se elige solo con resultados ya conocidos. Además,
el benchmark B4 del preprint tenía un error que lo convertía en una constante; está corregido.

Resultados en el mismo período (2022-08-22 a 2026-06-10): el híbrido (C6, C7) mantiene su AUC,
pero Prophet calibrado fuera de muestra mejora mucho y el híbrido ya no lo supera de forma
significativa. El mejor modelo a 1-3 días es XGBoost con rezagos del bloqueo más las variables de
prensa (B4); la prensa aporta sobre los rezagos solo a 1-2 días. El híbrido sí supera a una regla
ingenua (tasa de los últimos 7 días). Como alerta binaria, el F1 apenas supera a marcar todos los
días como bloqueo.

También apareció un quinto error: en prueba, el pronóstico de Prophet para el horizonte h era el
del día t+h-1 y no el de t+h. Explica la mayor parte de por qué Prophet (C1) parecía débil en el
preprint.

Los modelos se reentrenan cada semana en lugar de cada día (unos 40 minutos en vez de días). El
diagnóstico muestra que eso le cuesta a Prophet entre 0.01 y 0.02 de AUC; si algo, favorece al
híbrido, así que no es lo que le quita la ventaja.

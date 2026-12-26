# Data card: `processed/daily_features.csv.gz`

One row per day from 2020-08-15 to 2026-06-11 (2,127 days, no gaps).

| Column | Meaning |
|---|---|
| `date` (index) | calendar day `t` |
| `hubo_bloqueo` | target: 1 if at least one road event caused by social conflict was active on a critical route (routes 1, 4, 5, 6, 7, 25) on day `t` |
| `volumen_noticias` | number of national headlines published on day `t-1` after removing world, sports, entertainment and horoscope sections |
| `volumen_roll_3d`, `volumen_roll_7d` | trailing 3- and 7-day mean of the volume, as of `t-1` |
| `delta_volumen`, `zscore_volumen` | day-over-day change and 7-day z-score of the volume, as of `t-1` |
| `score_bloqueo_diario` | mean zero-shot "blockade" score of the day-`t-1` headlines |
| `nivel_bloqueo_max` | maximum zero-shot blockade level of the day-`t-1` headlines |
| `emb_0` … `emb_383` | relevance-weighted mean of the `paraphrase-multilingual-MiniLM-L12-v2` embeddings of the day-`t-1` headlines |

All features are lagged one day when the table is built (`src/blockade_forecast/features.py`), so
row `t` only contains information published before day `t`.

## Sources

- **Target:** road transitability events of Bolivia's road administration (ABC), as archived by
  Mauricio Foronda in [mauforonda/transitabilidad-bolivia](https://github.com/mauforonda/transitabilidad-bolivia),
  filtered to events labelled as social conflicts on the critical routes above. The archive is
  CC BY 4.0, with quarterly versions on Zenodo ([DOI 10.5281/zenodo.25572829](https://doi.org/10.5281/zenodo.25572829)).
  Only the derived daily 0/1 series is distributed here, not the archive's raw records. The ABC does not endorse
  and is not affiliated with this work.
- **Features:** about 915,000 headlines from a Bolivian news site, 2008 onward. Only daily
  aggregates are distributed here: no headline text, no URLs, no personal data. A daily mean of
  roughly 180 sentence embeddings cannot be turned back into the headlines.
- **Headline-level index:** published separately, without headline text, under CC BY 4.0
  ([Hugging Face](https://huggingface.co/datasets/rodrigosj/eju-tv-bolivia-news-index),
  [Zenodo](https://doi.org/10.5281/zenodo.25613562)). Its links keep the URL slug, which contains
  the headline.

## License

CC BY 4.0. The license covers this table and the derived variables, not eju.tv's content.

## Known limitations

- The end date of an event can be revised after the fact. The target is built from the final
  version of the reports, so a real-time system would see slightly noisier labels.
- The zero-shot scores come from a classifier run once over the whole corpus with fixed labels.
  It does not learn from outcomes, so it does not leak the target, but its label set was chosen
  by the authors after seeing the period.

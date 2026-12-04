# Public input data

## ElectricityLoadDiagrams20112014 (used by the electricity scripts)

- Creator: Artur Trindade. UCI Machine Learning Repository, 2015.
- DOI: https://doi.org/10.24432/C58C86
- Download: https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip (about 249 MB)
- Dataset record: https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
- License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/
- Content: `LD2011_2014.txt`, semicolon-separated with decimal commas. The first column is a timestamp in Portuguese time, and each other column is one of 370 clients. Values are kW for each 15-minute interval from 2011 to 2014.
- Checksums of the copy used to produce the saved results:

  | File | SHA-256 |
  |---|---|
  | `electricityloaddiagrams20112014.zip` | `f6c4d0e0df12ecdb9ea008dd6eef3518adb52c559d04a9bac2e1b81dcfc8d4e1` |
  | `LD2011_2014.txt` inside it | `d51565f2cb5a6b768d06ba1bbd3c084c6e2f3aab07f00c6f2dcb80e90175124b` |

  `scripts/build_daily_load.py` reads either the zip file or the extracted text file.

The client-level decisions and daily replay costs derive from Artur Trindade's ElectricityLoadDiagrams20112014. We aggregated quarter-hour readings to daily kWh and calculated the forecasts, orders and penalty comparisons. The client-level paired comparisons use the same data. These are `results/electricity/client_days.csv.gz`, `results/electricity/daily_costs.csv` and the rows of `results/electricity/paired_comparisons.csv` whose `panel` is `portugal`.

## Open Power System Data, time series package, version 2020-10-06

- DOI: https://doi.org/10.25832/time_series/2020-10-06
- File used: `time_series_60min_singleindex.csv` of that version, SHA-256 `6a7f2bc571314cbf9c321cc03437691cd4be95c3a6f075e60ff99e8035c704c8`.
- Package page, with its list of sources: https://data.open-power-system-data.org/time_series/2020-10-06/
- Use: a secondary check on national load. The `external` rows of `results/electricity/paired_comparisons.csv` contain our aggregate comparisons computed from national actual-load series published by Open Power System Data, using ENTSO-E Transparency Platform load data, for Belgium, Germany and the Netherlands. The replication package distributes those comparison results. No script in this repository reads the package.
- Terms: the package page lists the sources of each series. Their terms apply to the underlying load data. This repository does not relicense them.

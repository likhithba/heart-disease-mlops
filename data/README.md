# Data

## Source
UCI Machine Learning Repository, **Heart Disease** (dataset id 45)
- Page: https://archive.ics.uci.edu/dataset/45/heart+disease
- Archive: https://archive.ics.uci.edu/static/public/45/heart+disease.zip
- DOI: 10.24432/C52P4X - Licence: CC BY 4.0
- Citation: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository.

## Acquisition
- `raw/` holds the official archive contents **byte-for-byte** (never edited). `raw/download_manifest.json` records
  how and when they were obtained plus SHA-256 checksums
  (`processed.cleveland.data` sha256 = `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`, 18,461 bytes).
- Automated: `python -m src.data.download_data`. Manual download: `python -m src.data.download_data --from-local <zip|folder>`.
- The committed copy was downloaded manually from the UCI page (the build environment could not reach UCI) and imported with `--from-local`.

## Which file and why
The archive has data from four hospitals. We use **`processed.cleveland.data`** (Cleveland Clinic, 303 patients):
- it is the 14-attribute subset used by virtually all published work on this dataset;
- the UCI `WARNING` file says the raw `cleveland.data` is corrupted while `processed.cleveland.data` "seems to be in good shape";
- the other sites (Hungary, Switzerland, VA Long Beach) have far more missing values (e.g. `ca`, `thal`, `slope`), and mixing sites adds a site/distribution shift we do not model.

## Format
Headerless CSV, 14 numeric columns, `?` = missing. Column order (attribute numbers from `heart-disease.names`):

| # | Column | Meaning | Values | Role |
|---|---|---|---|---|
| 3 | age | age in years | 29-77 observed | numeric |
| 4 | sex | sex | 1 male, 0 female | categorical |
| 9 | cp | chest pain type | 1 typical angina, 2 atypical angina, 3 non-anginal, 4 asymptomatic | categorical |
| 10 | trestbps | resting blood pressure (mm Hg) | 94-200 | numeric |
| 12 | chol | serum cholesterol (mg/dl) | 126-564 | numeric |
| 16 | fbs | fasting blood sugar > 120 mg/dl | 1 true, 0 false | categorical |
| 19 | restecg | resting ECG | 0 normal, 1 ST-T abnormality, 2 LV hypertrophy | categorical |
| 32 | thalach | maximum heart rate achieved | 71-202 | numeric |
| 38 | exang | exercise-induced angina | 1 yes, 0 no | categorical |
| 40 | oldpeak | ST depression induced by exercise | 0-6.2 | numeric |
| 41 | slope | slope of peak exercise ST segment | 1 up, 2 flat, 3 down | categorical |
| 44 | ca | major vessels coloured by fluoroscopy | 0-3 (4 missing) | numeric (count) |
| 51 | thal | thallium stress test | 3 normal, 6 fixed defect, 7 reversible defect (2 missing) | categorical |
| 58 | num | angiographic disease status | 0 (<50% narrowing), 1-4 (>50%) | target |

## Processed file
`processed/heart_cleveland_clean.csv` (written by `python -m src.data.preprocessing`): named columns, `?` -> empty/NaN,
domain-validated, exact duplicates removed (none found), `num` replaced by binary `target = (num > 0)`
(164 x 0, 139 x 1). **Missing values are intentionally left in**; they are imputed inside the model pipeline using
training-split statistics only, to avoid leakage.

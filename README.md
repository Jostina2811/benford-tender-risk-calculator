# Tender Risk Calculator

A calculator-style screening tool for Indian government procurement tenders. It scores a single
tender, or every row of an uploaded file, on how statistically unusual it looks next to a
baseline of past tenders — a 0-100 **risk score**, for a human auditor to review. It is not a
fraud predictor.

Built for the final-year project *"A Hybrid Statistical-Machine Learning Framework Based on
Multiple Benford's Law for Anomaly Detection in Government Procurement Data: Evidence from
India."*

> Risk score indicates statistical unusualness compared to a baseline, not proof of fraud.

## What's in this project

```
app.py                     Streamlit app (Single Tender + Upload File + How it works)
tenderrisk/                 Shared Python package
  benford.py                 Benford's Law digit tests
  preprocess.py               Cleaning, column auto-detection, value parsing
  model.py                    HDBSCAN + Isolation Forest + autoencoder, scoring, reasons
  charts.py                   Matplotlib chart builders used by the app
scripts/
  fit_baseline.py              Fits the baseline offline and saves it to models/
  evaluate.py                  Reproduces every number/figure in results/ (paper Section IV)
models/                      Saved, fitted baseline (output of fit_baseline.py)
data/
  reference_clean.csv          The cleaned reference dataset (output of cleaning step)
results/
  results_summary.md           Drop-in draft for your paper's Results section
  tables/*.csv                 Every table in results_summary.md, as CSV
  figures/*.png                Every figure in results_summary.md
  evaluation_numbers.json      Same numbers as JSON, for re-use
docs/
  mentor_explanation.md        Plain-language explanation to present to your mentor
sample_data/                 Three test files (tiny / medium / large) for demoing the app
tests/
  test_app.py                  Automated end-to-end tests of the app (31 checks)
requirements.txt
.streamlit/config.toml       App theme
```

## Quickstart (run it yourself)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). The app loads the baseline
already saved in `models/` — you do not need to refit anything to use it.

To try the upload mode without your own file, use anything in `sample_data/`:
- `sample_tiny_40rows.csv` — too small for a reliable Benford verdict; shows the warning.
- `sample_medium_600rows.csv` — enough for the first-digit test, not the first-two-digit test.
- `sample_large_3000rows.csv` — enough for both; column headers are deliberately renamed
  (`tender_value_amount`, `buyer_name`, ...) to demonstrate the auto-detected column mapping.

## Re-fitting the baseline on your own data

The baseline in `models/` was fitted on your two supplied files (FY 2020-21 and 2021-22,
combined and cleaned to **8,532 reference tenders**). To refit from scratch, e.g. on an updated
or different dataset:

```bash
python scripts/fit_baseline.py --raw path/to/dataset_1.csv path/to/dataset_2.csv
```

This re-cleans the raw files, saves the cleaned set to `data/reference_clean.csv`, fits
HDBSCAN + Isolation Forest + the autoencoder, and overwrites `models/`. Takes under a minute.

## Reproducing the paper numbers

```bash
python scripts/evaluate.py
```

Takes about 2.5 minutes (it refits the baseline 5 times for cross-fitted, held-out scoring).
Writes `results/results_summary.md`, `results/tables/*.csv` and `results/figures/*.png`, all
freshly computed — nothing in that folder is hand-typed.

## Running the tests

```bash
python tests/test_app.py
```

Runs the app headlessly (via Streamlit's `AppTest`) through both modes — form submission,
file upload with column auto-detection, the Benford reliability warnings, error handling — and
reports pass/fail for 31 checks. All 31 currently pass.

## Hosting it for free (Streamlit Community Cloud)

1. Push this whole folder to a **public GitHub repository** (Community Cloud needs to read
   `app.py`, `requirements.txt`, `tenderrisk/`, and the `models/` folder you already have — the
   fitted baseline is small, about 1.6 MB, so it's fine to commit directly).
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, click
   **"New app"**.
3. Pick your repository, the branch (usually `main`), and set **Main file path** to `app.py`.
4. Click **Deploy**. The first build takes a few minutes (installing `requirements.txt`,
   including `hdbscan`, which compiles from source — this is normal).
5. You'll get a public URL like `https://<something>.streamlit.app` to share with your mentor.

If you'd rather not make the repo public, Community Cloud also supports private repos on a free
tier tied to your GitHub account — the deploy steps are the same.

## Honesty notes carried through from the brief

- There are no confirmed-fraud labels in this data. Every detection number in
  `results/results_summary.md` comes from a **synthetic-injection evaluation** (manipulations I
  inject myself into held-out data), clearly labelled as such — not from real fraud.
- Tender value here is the tender's **estimated** value (OCDS `tender/value/amount`), not the
  final awarded value; the app and the results document say this explicitly.
- `docs/mentor_explanation.md` includes a worked-through explanation of one counterintuitive
  finding (why inflating a value by a random wide-range multiplier can make Benford's Law
  conformity look *better*, not worse) so you can field questions on it confidently.

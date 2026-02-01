# Executive Membership Churn Studio

A FastAPI + vanilla JS starter to ingest member data, select variables without code, and train an interpretable logistic regression baseline for churn detection.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\\Scripts\\activate on Windows
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Open `http://localhost:8000` to use the UI.

### Frontend-only dev server

```bash
npm install
npm run dev
```

This serves the `frontend/` folder via Vite on port 5173 for rapid UI tweaks. The World 50 demo loads automatically without the Python API; start FastAPI only when you want to ingest your own CSVs.

## What it does

- Upload a CSV; it is kept in memory for the session.
- View detected columns and a five-row preview.
- Pick a binary target and any feature columns (numeric or categorical).
- Train logistic regression with sane defaults: median/mode imputation, scaling for numeric fields, one-hot encoding for categoricals, optional class balancing, and test split control.
- See accuracy, precision, recall, F1, ROC AUC, plus per-field coefficients, p-values, correlations, and plain-English interpretations for transparency.

## API surface

- `POST /api/upload` – multipart CSV upload; returns `dataset_id`, columns, row count, and a preview.
- `GET /api/datasets/{dataset_id}/columns` – column metadata (dtype, unique count, missing).
- `POST /api/datasets/{dataset_id}/train` – JSON body with `target`, `features`, `test_size`, `class_weight` (`balanced` or null), `max_iter`; returns metrics and ranked coefficients.

## Notes and next steps

- Data is in-memory only; swap `DataStore` for a database/blob to persist uploads.
- Extend the trainer with cross-validation, threshold tuning, and calibration to push beyond the baseline.
- Add prediction/export endpoints if you want to score new cohorts or download artifacts.

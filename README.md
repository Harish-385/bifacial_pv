# Bifacial PV — Rear Irradiance Reconstruction & Power Uncertainty

Web application serving precomputed ML outputs from the NREL BEST Field Row 9 bifacial PV study (`ml/bifacial_experiments.py`) through **PostgreSQL**, **FastAPI**, and **React (Vite + TypeScript + Recharts)**.

No models are retrained or run on the fly; all predictions, metrics, conformal intervals, outage summaries, bias propagation curves, and SHAP importances are loaded from `data/` into PostgreSQL via `backend/seed/seed.py`.

## Project Structure

```text
bifacial-app/
├── docker-compose.yml
├── README.md
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── db.py
│   │   ├── models.py
│   │   └── routers/api.py
│   └── seed/seed.py
├── frontend/
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   └── src/
│       ├── api.ts
│       ├── App.tsx
│       ├── components/
│       └── pages/
├── data/
│   ├── BEST_Row9_.csv
│   ├── test_predictions.csv
│   ├── results.json
│   ├── outage_summary.csv
│   ├── error_propagation_bias.csv
│   ├── shap_rear_model.csv
│   └── shap_power_model.csv
└── ml/
    └── bifacial_experiments.py
```

## Option 1: Run with Docker Compose

1. Start PostgreSQL, FastAPI, and the React frontend:
   ```bash
   docker compose up -d --build
   ```
2. Seed the PostgreSQL database (filters `BEST_Row9_.csv` to `ts >= 2019-07-01` to exclude June 2019):
   ```bash
   docker compose exec backend python -m seed.seed
   ```
3. Open the app at `http://localhost:5173` (API docs at `http://localhost:8000/docs`).

## Option 2: Run Locally (Local PostgreSQL + Uvicorn + Vite)

### 1. Database & Seed
Ensure PostgreSQL is running on `localhost:5432` with database `final_yr_project` (user `postgres`, password `123`), then seed:
```bash
cd backend
pip install -r requirements.txt
python -m seed.seed
```

Expected seeded counts:
- `measurements`: `18494` rows (`ts >= 2019-07-01`)
- `predictions`: `5964` rows
- `model_metrics`: `174` rows
- `outage_results`: `24` rows
- `propagation`: `9` rows
- `feature_importance`: `17` rows

### 2. Backend (FastAPI)
```bash
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`. Vite proxies `/api/*` to `http://localhost:8000`.

## API Endpoints

- `GET /api/health` — DB health check and table row counts
- `GET /api/series?start=&end=&resolution=auto` — measurements (auto-downsampled to `15m` / `1h` / `1d` for long ranges)
- `GET /api/predictions?start=&end=&resolution=auto` — measured + predicted rear irradiance, Models A/B/C, and `[lo, hi]` 90% interval
- `GET /api/metrics?task=rear|power|uncertainty|parametric|summary` — flattened `results.json` metrics
- `GET /api/outage-summary` — simulated outage duration errors
- `GET /api/propagation` — rear-bias sensitivity curve
- `GET /api/importance?model=rear|power` — SHAP feature importances

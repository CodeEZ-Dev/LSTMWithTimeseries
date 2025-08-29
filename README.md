Microsoft Stock Forecasting (LSTM)

Small project that trains an LSTM to forecast Microsoft (or other) stock close prices and exposes a FastAPI endpoint for the frontend to call. A minimal Next.js frontend is included under `frontend/` that calls the API and renders a chart.

Files & structure
- `main.py` — trains the LSTM, saves artifacts to `artifacts/` (`lstm_model.keras` and `scaler.joblib`).
- `api.py` — FastAPI server that loads saved artifacts and exposes POST `/forecast`.
- `data/MicrosoftStock.csv` — historical data used for training and seeding forecasts.
- `frontend/` — Next.js app (dev server runs on port 3000).
- `requirements.txt` — Python dependencies for model and API.

Quick start (Python / API)
1. Create a virtual environment and install Python deps:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Train the model (this will create `artifacts/lstm_model.keras` and `artifacts/scaler.joblib`):

```bash
python3 main.py
```

3. Run the API (FastAPI + uvicorn):

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

API contract
- POST /forecast
	- Request JSON: { "horizon": <int> }
		- `horizon` is interpreted as number of years to forecast (integer >= 1).
	- Response JSON: { "dates": ["YYYY-MM-DD", ...], "forecasts": [<float>, ...] }
		- The API returns one forecast per year (end-of-year trading date) for the next `horizon` years.

Notes
- The API expects trained artifacts in `artifacts/`. If they are missing, run `python3 main.py` to train and create artifacts.
- CORS is enabled for `http://localhost:3000` so the included Next.js frontend can call the API during development.

Frontend (Next.js)
1. Install dependencies and run dev server:

```bash
cd frontend
npm install
npm run dev
```

2. Open http://localhost:3000
- Enter the number of years (integer) and click Forecast. The frontend will call `http://127.0.0.1:8000/forecast` and plot the returned yearly forecasts.

Troubleshooting
- If the frontend shows CORS errors, ensure the API is running at `127.0.0.1:8000` and `api.py` has CORSMiddleware enabled.
- If the API raises "Artifacts directory not found", run `python3 main.py` to generate the artifacts.
- For slow chart rendering with very large horizons, the frontend downsamples points; consider reducing `horizon` or increasing the downsample threshold in `frontend/pages/index.js`.

Next steps / Improvements
- Return model metrics (RMSE/MAE) in the API response and show them in the UI.
- Version the saved model and add an endpoint to list available models.
- Add tests and CI configuration.


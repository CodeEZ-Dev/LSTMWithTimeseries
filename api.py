from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras
from pathlib import Path

app = FastAPI(title='Stock Forecast API')

# Allow the Next.js dev server to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ARTIFACTS_DIR = Path('artifacts')
MODEL_PATH = ARTIFACTS_DIR / 'lstm_model.keras'
SCALER_PATH = ARTIFACTS_DIR / 'scaler.joblib'

# Load model and scaler at startup
model = None
scaler = None


class ForecastRequest(BaseModel):
    horizon: int = 5  # number of years to forecast


class ForecastResponse(BaseModel):
    dates: list
    forecasts: list


@app.on_event('startup')
def load_artifacts():
    global model, scaler
    if not ARTIFACTS_DIR.exists():
        raise RuntimeError('Artifacts directory not found. Train the model first by running main.py')
    model = keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)


@app.post('/forecast', response_model=ForecastResponse)
def forecast(req: ForecastRequest):
    """
    Generate a yearly forecast for the next `horizon` years.
    The model predicts day-by-day but we return only one forecast per year
    (taken as the prediction at the last trading day of each future year).
    """
    years = max(1, int(req.horizon))
    days_per_year = 252
    horizon_days = years * days_per_year

    # Load historical close prices from the data file to seed the prediction
    data = pd.read_csv('data/MicrosoftStock.csv', parse_dates=['date'])
    stock_close = data.filter(['close']).values
    scaled_data = scaler.transform(stock_close)

    # prepare last 60 days
    last_60_scaled = scaled_data[-60:]
    temp_input = last_60_scaled.tolist()

    yearly_outputs = []
    yearly_dates = []

    last_date = data['date'].max()
    # generate the future business dates once
    future_dates_all = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=horizon_days)

    # iterate day-by-day but only capture the prediction at the end of each year
    for i in range(horizon_days):
        x_input = np.array(temp_input[-60:]).reshape(1, 60, 1)
        yhat = model.predict(x_input, verbose=0)
        temp_input.append([yhat[0][0]])
        # if this index corresponds to an end-of-year (every days_per_year days), record it
        if (i + 1) % days_per_year == 0:
            # pick the corresponding date from the generated future dates
            date_for_year = future_dates_all[i]
            yearly_dates.append(date_for_year)
            yearly_outputs.append(yhat[0][0])

    # invert scaling for the yearly outputs
    future_preds_yearly = scaler.inverse_transform(np.array(yearly_outputs).reshape(-1, 1)).flatten()

    return ForecastResponse(dates=[d.strftime('%Y-%m-%d') for d in yearly_dates], forecasts=[float(x) for x in future_preds_yearly])


@app.get('/', tags=['root'])
def read_root():
    return {"message": "Stock Forecast API. Use POST /forecast or visit /docs for interactive docs."}


@app.get('/favicon.ico')
def favicon():
    # Return empty response with 204 so browsers stop requesting favicon and avoid 404 logs
    return Response(status_code=204)

from tensorflow import keras
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt 
import seaborn as sns
import os
from datetime import datetime
import argparse
import joblib
from pathlib import Path

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow logging
data = pd.read_csv('data/MicrosoftStock.csv')
print(data.head())
print(data.info())
print(data.describe())


# Initial Data Visualization 
# Plot -1 Open and Close prices of time 

plt.figure(figsize=(12, 6))
plt.plot(data['date'], data['open'], label='Open Price', color='blue')
plt.plot(data['date'], data['close'], label='Close Price', color='orange')
plt.title('Open and Close Prices Over Time')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
#plt.show()

# Plot-2 Trading Volume (Check for Outliers)

plt.figure(figsize=(12, 6))
plt.plot(data['date'], data['volume'], label='Trading Volume', color='green')
plt.title('Trading Volume Over Time')
plt.xlabel('Date')
plt.ylabel('Volume')
plt.legend()
#plt.show()

#Drop non-numeric columns
numeric_data = data.select_dtypes(include=["int64", "float64"])

# Plot -3 - Check for correlation between features
plt.figure(figsize=(12, 6))
sns.heatmap(numeric_data.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Features Correlation Heatmap')
#plt.show()

# Convert the data into Date time then create a date filter
data['date'] = pd.to_datetime(data['date'])

prediction = data.loc[
    (data['date'] > datetime(2013, 1, 1)) & 
    (data['date'] < datetime(2018, 1, 1))
]


plt.figure(figsize=(12, 6))
plt.plot(prediction['date'], prediction['close'], label='Close Price', color='orange')
plt.title('Close Price Prediction')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
#plt.show()

# Prepare for the LSTM model (Sequential)
stock_close = data.filter(['close'])
dataset = stock_close.values # Convert to numpy array
training_data_len = int(np.ceil(len(dataset) * 0.95)) # 95% for training

#Preprocessing stages 
scaler = StandardScaler()
scaled_data = scaler.fit_transform(dataset)

training_data = scaled_data[:training_data_len] #95% of the data
X_train,y_train = [],[]

# Create a sliding window for our stock (60 days)
for i in range(60, len(training_data)):
    X_train.append(training_data[i-60:i, 0])
    y_train.append(training_data[i, 0])

X_train, y_train = np.array(X_train), np.array(y_train)

X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))

#Build the model 
model = keras.Sequential()

# First Layer 
model.add(keras.layers.LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], 1)))

# Second Layer 
model.add(keras.layers.LSTM(64, return_sequences=False))

# Third  Layer (Dense)
model.add(keras.layers.Dense(128, activation='relu'))

# Fourth Layer (Dropout)
model.add(keras.layers.Dropout(0.5))

# Final output layer
model.add(keras.layers.Dense(1))

model.summary() 
model.compile(optimizer='adam', loss='mae', metrics=[keras.metrics.RootMeanSquaredError()])

training = model.fit(X_train, y_train, batch_size=32, epochs=20, validation_split=0.2)

# Save model and scaler for serving (use .keras extension for Keras native format)
artifacts_dir = Path('artifacts')
artifacts_dir.mkdir(parents=True, exist_ok=True)
model_path = artifacts_dir / 'lstm_model.keras'
model.save(model_path)
joblib.dump(scaler, artifacts_dir / 'scaler.joblib')
print(f"Saved model to {model_path.resolve()} and scaler to {(artifacts_dir / 'scaler.joblib').resolve()}")

# Prep the test data 
test_data = scaled_data[training_data_len - 60:]

# X_test will hold the input windows, y_test holds the actual (unscaled) targets from the dataset
X_test, y_test = [], dataset[training_data_len:]
for i in range(60, len(test_data)):
    X_test.append(test_data[i-60:i, 0])
    

X_test  = np.array(X_test)
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

# Make a prediction
predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)


# Plotting data 
train = data[:training_data_len]
test = data[training_data_len:]

test = test.copy()
test['Predictions'] = predictions

plt.figure(figsize=(12, 6))
plt.plot(train['date'], train['close'], label='Train Actual', color='blue')
plt.plot(test['date'], test['close'], label='Test Actual', color='orange')
plt.plot(test['date'], test['Predictions'], label='Test Predictions', color='green')
plt.title('Stock Price Prediction')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.show()

# Evaluation on test set
rmse = np.sqrt(mean_squared_error(test['close'], test['Predictions']))
mae = mean_absolute_error(test['close'], test['Predictions'])
print(f"Test RMSE: {rmse:.4f}")
print(f"Test MAE: {mae:.4f}")

# ---------------------
# Multi-day forecasting (iterative) using the last 60 days
# ---------------------
forecast_days = 30  # number of days to forecast (business days)

# start with the last 60 days from the scaled data
last_60_scaled = scaled_data[-60:]

temp_input = last_60_scaled.tolist()
lst_output = []

for i in range(forecast_days):
    x_input = np.array(temp_input[-60:]).reshape(1, 60, 1)
    yhat = model.predict(x_input, verbose=0)
    # append prediction (scaled) to the sliding window
    temp_input.append([yhat[0][0]])
    lst_output.append(yhat[0][0])

# invert scaling to original price space
future_preds = scaler.inverse_transform(np.array(lst_output).reshape(-1, 1)).flatten()

# build future dates (business days) starting after the last date in the dataset
last_date = data['date'].max()
future_dates = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=forecast_days)

future_df = pd.DataFrame({'date': future_dates, 'forecast': future_preds})

# Plot historical close and future forecast
plt.figure(figsize=(12, 6))
plt.plot(data['date'], data['close'], label='Historical Close', color='blue')
plt.plot(future_df['date'], future_df['forecast'], label=f'{forecast_days}-Day Forecast', color='red')
plt.title(f'{forecast_days}-Day Stock Price Forecast')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.show()

def train_and_export():
    # Function exists so api or other modules can import this file without retraining
    pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train LSTM stock model or export artifacts')
    parser.add_argument('--train', action='store_true', help='Train model (default behavior)')
    args = parser.parse_args()
    # Running the file normally already trains; nothing special to do here.
    # The model and scaler were saved after training above.

from tensorflow import keras
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt 
import seaborn as sns
import os
from datetime import datetime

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

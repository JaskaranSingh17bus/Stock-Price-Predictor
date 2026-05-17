import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns

df = pd.read_csv("ITC.csv")

# print(df.head())
# print(df.shape)
# print(df.info())

# step 1 - cleaning data

#checking missing value
# print(df.isnull().sum()) # yes we have the missing value.

#filling missing value with fillna function and median function.


# df.columns = df.columns.str.strip()

#date fix
df['Date'] = pd.to_datetime(df['Date'])
df['Trades'] = df['Trades'].fillna(df['Trades'].median())
df['Deliverable Volume'] = df['Deliverable Volume'].fillna(df['Deliverable Volume'].median())
df['%Deliverble'] = df['%Deliverble'].fillna(df['%Deliverble'].median())
# print(df.columns)
print(df.isnull().sum())

#now we are going to visualize the graph
plt.figure(figsize=(12,6))
plt.plot(df['Date'], df['Close'])
plt.title("Stock Price History")
plt.xlabel('Date')
plt.ylabel('Close')
plt.show()
plt.close()

# we are adding moving average indicator to the graph
df['MA50'] = df['Close'].rolling(50).mean()
df['MA200'] = df['Close'].rolling(200).mean()
#we have used rolling function it is going to repeat after 50 points

plt.figure(figsize=(12,6))
plt.plot(df['Date'], df['Close'], label = "Close Price")
plt.plot(df['Date'], df['MA50'], label = "50 Day MA")
plt.plot(df['Date'], df['MA200'], label = "200 Day MA")
plt.title("ITC Stock Pirce with Moving Average")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()
plt.close()

#now we are plotting volume graph
plt.figure(figsize=(12,4))
plt.bar(df['Date'], df['Volume'])
plt.title("ITC Trading Volume")
plt.xlabel("Date")
plt.ylabel("Volume")
plt.legend()
plt.show()

#Daily Returns
df['Daily Returns'] = df['Close'].pct_change()
plt.figure(figsize=(12,4))
plt.plot(df['Date'], df['Daily Returns'])
plt.title('ITC Daily Returns')
plt.xlabel('Date')
plt.ylabel("Returns")
plt.show()
plt.close()

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

X = df[['Open', 'High', 'Low', 'Volume']]
y = df['Close']

# spliting the train data and the test data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# training the model 
model = LinearRegression()
model.fit(X_train, y_train)

# predicting the model
y_pred = model.predict(X_test)

# Evaluation
print(f"R2 Score: {r2_score(y_test, y_pred)}")
import numpy as np
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"RMSE: {rmse}")

#actual vs predicted graphs
plt.figure(figsize=(12,6))
plt.plot(y_test.values, label = 'Actual')
plt.plot(y_pred, label = "predicted")
plt.title("Actual vs Predicted Stock Price")
plt.legend()
plt.show()
plt.close()

# Adding Random Forest Regressor

from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

print(f"Random Forest R2: {r2_score(y_test, rf_pred)}")
print(f"Random Forest RMSE: {np.sqrt(mean_squared_error(y_test, rf_pred))}")


importances = rf_model.feature_importances_
features = ['Open', 'High', 'Low', 'Volume']

plt.figure(figsize=(8,4))
plt.bar(features, importances)
plt.title('Feature Importance')
plt.show()

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(df[['Close']])

# preparing data for LSTM 
X_lstm, y_lstm = [], []
for i in range(60, len(scaled_data)):
    X_lstm.append(scaled_data[i-60:i ,0])
    y_lstm.append(scaled_data[i, 0])

X_lstm = np.array(X_lstm)
y_lstm = np.array(y_lstm)

X_lstm = X_lstm.reshape(X_lstm.shape[0], X_lstm.shape[1], 1)

# LSTM model
lstm_model = Sequential([
    LSTM(50, return_sequences = True, input_shape=(60, 1)),
    LSTM(50),
    Dense(1)
])

lstm_model.compile(optimizer = 'adam', loss = 'mse')
lstm_model.fit(X_lstm, y_lstm, epochs = 10, batch_size = 32)


# LSTM Prediction Graph

lstm_pred = lstm_model.predict(X_lstm)
lstm_pred = scaler.inverse_transform(lstm_pred)
actual = scaler.inverse_transform(y_lstm.reshape(-1,1))

plt.figure(figsize=(12,6))
plt.plot(actual, label='Actual')
plt.plot(lstm_pred, label='LSTM predicted')
plt.title('LSTM stock Price Prediction')
plt.xlabel("Days")
plt.ylabel("Price")
plt.legend()
plt.show()
plt.close()

import pickle

pickle.dump(rf_model, open('stock_model.pkl', 'wb'))

# SAVING LSTM FILE
lstm_model.save('lstm_model.h5')

print("All Models Saved")
print("Project Complete")
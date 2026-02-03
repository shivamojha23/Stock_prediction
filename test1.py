import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from datetime import datetime, timedelta

# ==========================================
# 1. CONFIGURATION (Safe for New Companies)
# ==========================================
stock_symbol = 'TMCV.NS'

# INSTEAD OF DATES, WE USE PERIOD="max"
# This tells yfinance: "Give me everything you have"
# It prevents errors for young companies like Zomato
print(f"Fetching data for {stock_symbol}...")
data = yf.download(stock_symbol, period="max")

# SAFETY CHECK: Stop if no data is found
if len(data) == 0:
    print(f"\n❌ ERROR: No data found for {stock_symbol}.")
    print("1. Check your internet connection.")
    print("2. The stock might be delisted or the symbol is wrong.")
    print("3. Try 'ZOMATO.BO' instead of 'ZOMATO.NS'.")
    exit() # Stop the program here

# Keep the Dates for printing later
dates = data.index
close_prices = data[['Close']].values

print(f"✅ Successfully downloaded {len(data)} days of data.")

# ==========================================
# ==========================================
# 2. SMART DATA PREPROCESSING
# ==========================================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

# --- INTELLIGENT ADJUSTMENT ---
# If the stock is young (less than 2 years of data), we reduce the requirement.
data_length = len(scaled_data)

if data_length < 500:
    time_step = 30  # For new stocks like Swiggy/Zomato (Short-term memory)
    print(f"⚠️ New Stock Detected! (Only {data_length} days data)")
    print(f"   -> Automatically reducing lookback to {time_step} days to improve accuracy.")
else:
    time_step = 100 # For old stocks like Reliance (Long-term memory)
    print(f"✅ Established Stock Detected ({data_length} days). Using {time_step} days lookback.")

def create_dataset(dataset, time_step=60):
    X, Y = [], []
    for i in range(len(dataset) - time_step - 1):
        a = dataset[i:(i + time_step), 0]
        X.append(a)
        Y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(Y)

X, y = create_dataset(scaled_data, time_step)

# SAFETY CHECK: If data is too small even for 30 days
if len(X) == 0:
    print("❌ ERROR: Not enough data to train. This stock is too new!")
    exit()

X = X.reshape(X.shape[0], X.shape[1], 1)

# Split 80% Training, 20% Testing
training_size = int(len(X) * 0.8)
X_train, X_test = X[0:training_size], X[training_size:len(X)]
y_train, y_test = y[0:training_size], y[training_size:len(y)]

# CRITICAL: Align Dates with Test Data
test_dates = dates[training_size + time_step + 1 : len(dates)]

# ==========================================
# 3. BUILD THE "PRO" MODEL (Optimized)
# ==========================================
print("Building Optimized Bidirectional LSTM Model...")
model = Sequential()

# Layer 1: Bidirectional LSTM (Reads data forwards and backwards)
model.add(Bidirectional(LSTM(100, return_sequences=True), input_shape=(time_step, 1)))
model.add(Dropout(0.3))  # Prevents overfitting

# Layer 2: Deep Learning Layer
model.add(LSTM(100, return_sequences=True))
model.add(Dropout(0.3))

# Layer 3: Consolidation
model.add(LSTM(50, return_sequences=False))
model.add(Dropout(0.2))

# Layer 4: Output
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# ==========================================
# 4. TRAIN THE MODEL
# ==========================================
# Early Stopping: Stops training if accuracy isn't improving to save time
early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)

print("Training AI (This may take 1-2 minutes)...")
history = model.fit(X_train, y_train,
                    batch_size=32,
                    epochs=100,
                    callbacks=[early_stop],
                    verbose=1)

# ==========================================
# 5. PREDICT & EVALUATE
# ==========================================
print("Predicting prices...")
predictions = model.predict(X_test)

# Convert back to Rupees/Dollars
predictions = scaler.inverse_transform(predictions)
real_values = scaler.inverse_transform(y_test.reshape(-1, 1))


# --- ACCURACY FUNCTION ---
def evaluate_model(real, pred):
    mse = mean_squared_error(real, pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(real, pred)
    r2 = r2_score(real, pred)

    print("\n==================================================")
    print(" 📊 MODEL ACCURACY REPORT")
    print("==================================================")
    print(f"RMSE (Root Mean Squared Error): ₹{rmse:.2f}")
    print(f"MAE  (Mean Absolute Error):     ₹{mae:.2f}")
    print(f"R² Score (Accuracy Strength):   {r2:.4f}")
    print("--------------------------------------------------")
    if r2 > 0.90:
        print("Result: EXCELLENT ✅ (The model understands the trend well)")
    elif r2 > 0.80:
        print("Result: GOOD 👍 (Usable for general trends)")
    else:
        print("Result: NEEDS IMPROVEMENT ⚠️ (Try increasing epochs or data)")
    print("==================================================\n")


# Clip arrays to match lengths exactly before evaluating
min_length = min(len(real_values), len(predictions), len(test_dates))
real_eval = real_values[:min_length]
pred_eval = predictions[:min_length]
date_eval = test_dates[:min_length]

evaluate_model(real_eval, pred_eval)

# ==========================================
# 6. VISUALIZATION & DAY-BY-DAY PRINT
# ==========================================
print("\n📅 RECENT PREDICTIONS (Last 10 Trading Days):")
print(f"{'DATE':<25} {'ACTUAL PRICE':<15} {'PREDICTED':<15} {'DIFF'}")
print("-" * 65)

# Loop through the last 10 entries
for i in range(-10, 0):
    try:
        date_str = date_eval[i].strftime('%A, %d %b %Y')
        real = real_eval[i][0]
        pred = pred_eval[i][0]
        diff = real - pred
        print(f"{date_str:<25} ₹{real:<14.2f} ₹{pred:<14.2f} {diff:+.2f}")
    except IndexError:
        pass
# ==========================================
# 7. PREDICT THE FUTURE (NEXT DAY)
# ==========================================
print("\n🔮 FUTURE PREDICTION")
print("==================================================")

# 1. Get the last 'time_step' days (100 days) of data
last_100_days = scaled_data[-time_step:]

# 2. Reshape it to match the model's expected input (1 sample, 100 steps, 1 feature)
last_100_days = last_100_days.reshape(1, time_step, 1)

# 3. Predict the next single price
future_pred = model.predict(last_100_days)

# 4. Convert back to Rupees
future_pred_actual = scaler.inverse_transform(future_pred)
predicted_price = future_pred_actual[0][0]

# 5. Get the last actual price to compare
last_actual_price = scaler.inverse_transform(scaled_data[-1].reshape(-1, 1))[0][0]

# 6. Calculate expected movement
change = predicted_price - last_actual_price
direction = "UP 🟢" if change > 0 else "DOWN 🔴"

print(f"Last Closing Price:    ₹{last_actual_price:.2f}")
print(f"Predicted Next Price:  ₹{predicted_price:.2f}")
print(f"Expected Movement:     {direction} (₹{abs(change):.2f})")
print("==================================================")
# Final Graph
plt.figure(figsize=(14, 7))
plt.plot(date_eval, real_eval, label="Real Market Price", color='green', linewidth=2)
plt.plot(date_eval, pred_eval, label="AI Prediction", color='red', linestyle='--', linewidth=2)
plt.title(f"{stock_symbol} - Final Prediction Model (Accuracy: {r2_score(real_eval, pred_eval):.2%})", fontsize=16)
plt.xlabel("Date", fontsize=12)
plt.ylabel("Price (INR)", fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
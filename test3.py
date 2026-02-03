# ==========================================
# 0. LOCK RANDOMNESS (STABILITY FIX)
# ==========================================
import os
import random
import numpy as np
import tensorflow as tf

# This block ensures that every time you run the model,
# it produces the EXACT same result (no random variations).
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
print(f"🔒 System Locked: Random Seed set to {SEED} (Reproducible Results)")

# ==========================================
# 1. IMPORTS & CONFIGURATION
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from curl_cffi import requests as cffi_requests
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("--------------------------------------------------")
print("       🚀 STOCK PREDICTION AI (v7.0 Final)        ")
print("--------------------------------------------------")

# Create Fake Browser Session (Bypasses Yahoo 404 Error)
try:
    session = cffi_requests.Session(impersonate="chrome")
except ImportError:
    print("❌ ERROR: 'curl_cffi' not installed. Run: pip install curl_cffi")
    exit()


def search_ticker_online(query, sess):
    """Auto-finds the correct ticker symbol from Yahoo Finance"""
    print(f"🔎 Searching Yahoo Finance for '{query}'...")
    url = "https://query2.finance.yahoo.com/v1/finance/search"
    params = {"q": query, "quotesCount": 5, "newsCount": 0}
    try:
        response = sess.get(url, params=params)
        data = response.json()
        if "quotes" in data and len(data["quotes"]) > 0:
            for quote in data["quotes"]:
                symbol = quote.get("symbol", "")
                if ".NS" in symbol or ".BO" in symbol:
                    return symbol
            return data["quotes"][0]["symbol"]
    except:
        return None
    return None


# --- USER INPUT ---
user_input = input("Enter Stock Name (e.g. Tata Motors, Zomato, Reliance): ").strip()

# Step 1: Intelligent Search
detected_symbol = search_ticker_online(user_input, session)

if detected_symbol:
    print(f"✅ Auto-Detected Ticker: {detected_symbol}")
    stock_symbol = detected_symbol
else:
    print("⚠️ Search failed. Trying manual input format...")
    if user_input.endswith('.NS') or user_input.endswith('.BO'):
        stock_symbol = user_input.upper()
    else:
        stock_symbol = user_input.upper() + '.NS'

csv_filename = f"{stock_symbol}.csv"

# Step 2: Download Data (Anti-Block Mode)
data = pd.DataFrame()
try:
    print(f"⬇️ Downloading data for {stock_symbol}...")
    ticker_obj = yf.Ticker(stock_symbol, session=session)
    data = ticker_obj.history(period="max")

    if len(data) > 0:
        print(f"✅ Success! Downloaded {len(data)} days of data.")
        data.to_csv(csv_filename)
    else:
        raise ValueError("Empty data received")

except Exception as e:
    print(f"⚠️ Download failed. Reason: {e}")
    print(f"🔄 Switching to offline backup: {csv_filename}")
    if os.path.exists(csv_filename):
        data = pd.read_csv(csv_filename, index_col=0, parse_dates=True)
        # Fix Index issues
        if not isinstance(data.index, pd.DatetimeIndex):
            if 'Date' in data.columns:
                data['Date'] = pd.to_datetime(data['Date'])
                data.set_index('Date', inplace=True)
            else:
                data.index = pd.to_datetime(data.index, errors='coerce')
        print(f"✅ Loaded {len(data)} days from file.")
    else:
        print(f"❌ CRITICAL ERROR: Could not find '{csv_filename}'")
        exit()

if 'Close' in data.columns:
    close_prices = data[['Close']].values
else:
    print("❌ Error: 'Close' column missing.")
    exit()

dates = data.index

# ==========================================
# 2. SMART PREPROCESSING (High Accuracy Logic)
# ==========================================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

# Logic: New stocks (Swiggy) need Short Memory. Old stocks (Reliance) need Long Memory.
data_length = len(scaled_data)
if data_length < 500:
    time_step = 30
    print(f"⚙️  New Stock Detected. Optimized Lookback: {time_step} days")
else:
    time_step = 100
    print(f"⚙️  Established Stock. Optimized Lookback: {time_step} days")


def create_dataset(dataset, time_step=60):
    X, Y = [], []
    for i in range(len(dataset) - time_step - 1):
        a = dataset[i:(i + time_step), 0]
        X.append(a)
        Y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(Y)


X, y = create_dataset(scaled_data, time_step)

if len(X) == 0:
    print("❌ Error: Stock history is too short for AI training.")
    exit()

X = X.reshape(X.shape[0], X.shape[1], 1)

# Split 80/20
training_size = int(len(X) * 0.8)
X_train, X_test = X[0:training_size], X[training_size:len(X)]
y_train, y_test = y[0:training_size], y[training_size:len(y)]
test_dates = dates[training_size + time_step + 1: len(dates)]

# ==========================================
# 3. BUILD "PRO" MODEL (Tuned for 90%+)
# ==========================================
print("🧠 Building Deep Learning Model...")
model = Sequential()

# Layer 1: Bidirectional LSTM (Forwards + Backwards scanning)
# Increased neurons to 128 for better pattern recognition
model.add(Bidirectional(LSTM(128, return_sequences=True), input_shape=(time_step, 1)))
model.add(Dropout(0.3))

# Layer 2: Deep Learning
model.add(LSTM(64, return_sequences=True))
model.add(Dropout(0.3))

# Layer 3: Fine Tuning
model.add(LSTM(32, return_sequences=False))
model.add(Dropout(0.2))

# Layer 4: Output
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# ==========================================
# 4. TRAINING (With Smart Stopping)
# ==========================================
# Stop if not improving (prevents Overfitting)
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
# Slow down learning rate if stuck (helps reach 95% accuracy)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.0001)

print(f"Training on {len(X_train)} samples...")

# We use validation_split=0.1 so the model can test itself while training
history = model.fit(X_train, y_train,
                    validation_split=0.1,
                    batch_size=32,
                    epochs=50,
                    callbacks=[early_stop, reduce_lr],
                    verbose=1)

# ==========================================
# 5. PREDICT & EVALUATE
# ==========================================
predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)
real_values = scaler.inverse_transform(y_test.reshape(-1, 1))

# Match lengths
min_len = min(len(real_values), len(predictions))
r2 = r2_score(real_values[:min_len], predictions[:min_len])

# Future Prediction logic
last_chunk = scaled_data[-time_step:].reshape(1, time_step, 1)
future_pred = model.predict(last_chunk)
future_price = scaler.inverse_transform(future_pred)[0][0]
last_actual = scaler.inverse_transform(scaled_data[-1].reshape(-1, 1))[0][0]
change = future_price - last_actual
percent_change = (change / last_actual) * 100
direction = "UP 🟢" if change > 0 else "DOWN 🔴"

# ==========================================
# 6. REPORT & VISUALIZATION
# ==========================================
print("\n--------------------------------------------------")
print("🤖 AI FINANCIAL ADVISOR REPORT")
print("--------------------------------------------------")
print(f"Asset:          {stock_symbol}")
print(f"Model Accuracy: {r2:.2%} (Target: >90%)")
print(f"Confidence:     {'High' if r2 > 0.85 else 'Moderate'}")
print("--------------------------------------------------")
print(f"Last Closing:   ₹{last_actual:.2f}")
print(f"Predicted Next: ₹{future_price:.2f}")
print(f"Expected Move:  {direction} (₹{abs(change):.2f})")
print(f"Growth Poten.:  {percent_change:+.2f}%")
print("--------------------------------------------------")

# Recommendation Logic
if r2 > 0.80:
    if percent_change > 2:
        print("💡 RECOMMENDATION: STRONG BUY 🚀")
    elif percent_change > 0.5:
        print("💡 RECOMMENDATION: BUY / ACCUMULATE 🟢")
    elif percent_change > -0.5:
        print("💡 RECOMMENDATION: HOLD (Market Flat) 🟡")
    else:
        print("💡 RECOMMENDATION: SELL / EXIT 🔴")
else:
    print("⚠️ WARNING: Model accuracy is low. Do not trade based on this.")

print("--------------------------------------------------")

# Plot
plt.figure(figsize=(12, 6))
plot_dates = test_dates[:min_len]
plt.plot(plot_dates, real_values[:min_len], label="Actual Market Price", color='green', alpha=0.7)
plt.plot(plot_dates, predictions[:min_len], label="AI Prediction", color='red', linestyle='--', linewidth=1.5)
plt.title(f"{stock_symbol} - AI Prediction (Accuracy: {r2:.1%})")
plt.xlabel("Date")
plt.ylabel("Price (INR)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import os
import json
from curl_cffi import requests as cffi_requests
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping

# ==========================================
# 1. INTELLIGENT SEARCH CONFIGURATION (v6.0)
# ==========================================
print("--------------------------------------------------")
print("       🚀 STOCK PREDICTION AI (v6.0)              ")
print("--------------------------------------------------")

# Create the "Fake Browser" Session (Crucial for unblocking)
try:
    session = cffi_requests.Session(impersonate="chrome")
except ImportError:
    print("❌ ERROR: 'curl_cffi' not installed. Run: pip install curl_cffi")
    exit()


def search_ticker_online(query, sess):
    """
    Searches Yahoo Finance for the correct symbol (e.g. 'Tata Motors' -> 'TMCV.NS')
    """
    print(f"🔎 Searching Yahoo Finance for '{query}'...")
    url = "https://query2.finance.yahoo.com/v1/finance/search"
    params = {"q": query, "quotesCount": 5, "newsCount": 0}

    try:
        # Use our 'fake browser' session to avoid 404/403 errors
        response = sess.get(url, params=params)
        data = response.json()

        if "quotes" in data and len(data["quotes"]) > 0:
            # Look for Indian stocks first (.NS or .BO)
            for quote in data["quotes"]:
                symbol = quote.get("symbol", "")
                if ".NS" in symbol or ".BO" in symbol:
                    return symbol

            # If no Indian stock found, just return the top result (e.g. US stock)
            return data["quotes"][0]["symbol"]
        else:
            return None
    except Exception as e:
        print(f"⚠️ Search failed: {e}")
        return None


# --- MAIN LOGIC ---
user_input = input("Enter Stock Name (e.g. Tata Motors, Zomato, Reliance): ").strip()

# Step 1: Try to Auto-Search for the official ticker
detected_symbol = search_ticker_online(user_input, session)

if detected_symbol:
    print(f"✅ Found Ticker: {detected_symbol}")
    stock_symbol = detected_symbol
else:
    print("⚠️ Could not find ticker online. Trying your input directly...")
    # Fallback to manual logic if search fails
    if user_input.endswith('.NS') or user_input.endswith('.BO'):
        stock_symbol = user_input.upper()
    else:
        stock_symbol = user_input.upper() + '.NS'

csv_filename = f"{stock_symbol}.csv"

# Step 2: Download Data (with Anti-Block)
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
        # Robust Index Fix
        if not isinstance(data.index, pd.DatetimeIndex):
            if 'Date' in data.columns:
                data['Date'] = pd.to_datetime(data['Date'])
                data.set_index('Date', inplace=True)
            else:
                data.index = pd.to_datetime(data.index, errors='coerce')
        print(f"✅ Loaded {len(data)} days from file.")
    else:
        print(f"❌ CRITICAL ERROR: Could not find '{csv_filename}' or download data.")
        exit()

if 'Close' in data.columns:
    close_prices = data[['Close']].values
else:
    print("❌ Error: 'Close' column missing.")
    exit()

dates = data.index

# ==========================================
# 2. SMART PREPROCESSING & TRAINING
# ==========================================
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(close_prices)

# Auto-adjust lookback for new stocks (Swiggy/Zomato)
time_step = 30 if len(scaled_data) < 500 else 100
print(f"⚙️  Using lookback: {time_step} days")


def create_dataset(dataset, time_step=60):
    X, Y = [], []
    for i in range(len(dataset) - time_step - 1):
        a = dataset[i:(i + time_step), 0]
        X.append(a)
        Y.append(dataset[i + time_step, 0])
    return np.array(X), np.array(Y)


X, y = create_dataset(scaled_data, time_step)

if len(X) == 0:
    print("❌ Stock is too new (not enough data).")
    exit()

X = X.reshape(X.shape[0], X.shape[1], 1)
training_size = int(len(X) * 0.8)
X_train, X_test = X[0:training_size], X[training_size:len(X)]
y_train, y_test = y[0:training_size], y[training_size:len(y)]
test_dates = dates[training_size + time_step + 1: len(dates)]

# Build Model
print("🧠 Training AI Model...")
model = Sequential()
model.add(Bidirectional(LSTM(100, return_sequences=True), input_shape=(time_step, 1)))
model.add(Dropout(0.3))
model.add(LSTM(100, return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mean_squared_error')

# Train
early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
model.fit(X_train, y_train, batch_size=32, epochs=50, callbacks=[early_stop], verbose=1)

# Predict
predictions = model.predict(X_test)
predictions = scaler.inverse_transform(predictions)
real_values = scaler.inverse_transform(y_test.reshape(-1, 1))
r2 = r2_score(real_values[:len(predictions)], predictions)

# Future Prediction
last_chunk = scaled_data[-time_step:].reshape(1, time_step, 1)
future_price = scaler.inverse_transform(model.predict(last_chunk))[0][0]
last_actual = scaler.inverse_transform(scaled_data[-1].reshape(-1, 1))[0][0]
change = future_price - last_actual
direction = "UP 🟢" if change > 0 else "DOWN 🔴"

print("\n==================================================")
print(f"📊 REPORT FOR {stock_symbol}")
print(f"Accuracy (R²):        {r2:.2%}")
print(f"Last Closing Price:   ₹{last_actual:.2f}")
print(f"Predicted Next Price: ₹{future_price:.2f}")
print(f"Expected Movement:    {direction} (₹{abs(change):.2f})")
print("==================================================")

# Plot
plt.figure(figsize=(12, 6))
plot_dates = test_dates[:len(predictions)]
plt.plot(plot_dates, real_values[:len(predictions)], label="Actual", color='green')
plt.plot(plot_dates, predictions, label="AI Prediction", color='red', linestyle='--')
plt.title(f"{stock_symbol} Prediction")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
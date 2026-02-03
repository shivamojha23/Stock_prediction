# ==========================================
# 0. SYSTEM LOCK & IMPORTS
# ==========================================
import os
import random
import numpy as np
import tensorflow as tf
import pandas as pd
import pandas_ta as ta
import yfinance as yf
from curl_cffi import requests as cffi_requests
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
from datetime import timedelta

# Lock Randomness
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("--------------------------------------------------")
print("   🏛️ GRANDMASTER AI (v12.0)                      ")
print("   (Stock + Market + Sector + RSI + PE Filter)    ")
print("--------------------------------------------------")

# ==========================================
# 1. INTELLIGENT SECTOR MAPPING
# ==========================================
try:
    session = cffi_requests.Session(impersonate="chrome")
except ImportError:
    print("❌ Critical: Run 'pip install curl_cffi'")
    exit()


def get_sector_symbol(stock_symbol):
    """
    Returns the Sector Index Ticker for a given stock.
    (e.g., Tata Motors -> Nifty Auto)
    """
    # Simple Map (You can add more)
    # Note: Yahoo Tickers for Nifty Indices usually start with ^CNX
    sector_map = {
        # AUTO
        "TMCV.NS": "^CNXAUTO", "TMPV.NS": "^CNXAUTO", "TATAMOTORS.NS": "^CNXAUTO",
        "MARUTI.NS": "^CNXAUTO", "M&M.NS": "^CNXAUTO", "HEROMOTOCO.NS": "^CNXAUTO",

        # IT
        "TCS.NS": "^CNXIT", "INFY.NS": "^CNXIT", "WIPRO.NS": "^CNXIT", "HCLTECH.NS": "^CNXIT",

        # BANK
        "HDFCBANK.NS": "^NSEBANK", "SBIN.NS": "^NSEBANK", "ICICIBANK.NS": "^NSEBANK", "AXISBANK.NS": "^NSEBANK",

        # METAL
        "TATASTEEL.NS": "^CNXMETAL", "JINDALSTEL.NS": "^CNXMETAL", "HINDALCO.NS": "^CNXMETAL",

        # ENERGY/OIL
        "RELIANCE.NS": "^CNXENERGY", "ONGC.NS": "^CNXENERGY", "NTPC.NS": "^CNXENERGY",
    }
    return sector_map.get(stock_symbol, None)


# ==========================================
# 2. FETCH DATA (The "Three Musketeers")
# ==========================================
user_input = input("Enter Stock (e.g. TATASTEEL, TCS): ").strip().upper()
if not (user_input.endswith('.NS') or user_input.endswith('.BO')):
    aliases = {"TATAMOTORS": "TMCV.NS", "ZOMATO": "ZOMATO.NS", "TATASTEEL": "TATASTEEL.NS", "TCS": "TCS.NS"}
    stock_symbol = aliases.get(user_input, user_input + '.NS')
else:
    stock_symbol = user_input

print(f"1️⃣  Fetching Stock: {stock_symbol}...")
stock_obj = yf.Ticker(stock_symbol, session=session)
stock_data = stock_obj.history(period="max")

# Fetch Market (Nifty 50)
print(f"2️⃣  Fetching Market Context (Nifty 50)...")
market_data = yf.Ticker("^NSEI", session=session).history(period="max")

# Fetch Sector
sector_symbol = get_sector_symbol(stock_symbol)
sector_data = None
if sector_symbol:
    print(f"3️⃣  Fetching Sector Context ({sector_symbol})...")
    sector_data = yf.Ticker(sector_symbol, session=session).history(period="max")
else:
    print("⚠️ Sector not mapped. Using Market Trend only.")

# MERGE LOGIC
# We merge Market first
df = pd.merge(stock_data[['Close']], market_data[['Close']], left_index=True, right_index=True,
              suffixes=('_Stock', '_Market'))

# We merge Sector if available
if sector_data is not None:
    df = pd.merge(df, sector_data[['Close']], left_index=True, right_index=True)
    df.rename(columns={'Close': 'Close_Sector'}, inplace=True)
else:
    # If no sector, we just duplicate Market column to keep dimensions safe
    df['Close_Sector'] = df['Close_Market']

print(f"✅ Data Fusion Complete: {len(df)} synced trading days.")

# ==========================================
# 3. FEATURE ENGINEERING (5-Layer Brain)
# ==========================================
# 1. Stock Price
# 2. Market Price
# 3. Sector Price
# 4. RSI (Technical Momentum)
# 5. Day of Week (Calendar Logic)

df['RSI'] = ta.rsi(df['Close_Stock'], length=14)
df['DayOfWeek'] = df.index.dayofweek
df.dropna(inplace=True)

features = ['Close_Stock', 'Close_Market', 'Close_Sector', 'RSI', 'DayOfWeek']
dataset = df[features].values

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# Cutoff for Time Travel (Hide last 7 days)
real_today = df.index[-1]
cutoff_date = real_today - timedelta(days=8)
cutoff_idx = df.index.get_loc(df[df.index <= cutoff_date].index[-1])

train_data = scaled_data[:cutoff_idx]
test_data = scaled_data[cutoff_idx:]

# Configuration
time_step = 60
forecast_days = 7


# ==========================================
# 4. PREPARE DATA
# ==========================================
def create_multistep_dataset(dataset, time_step, forecast_days):
    X, Y = [], []
    for i in range(len(dataset) - time_step - forecast_days + 1):
        X.append(dataset[i:(i + time_step)])
        # Target: ONLY Stock Price (Column 0)
        Y.append(dataset[i + time_step: i + time_step + forecast_days, 0])
    return np.array(X), np.array(Y)


X, y = create_multistep_dataset(train_data, time_step, forecast_days)

if len(X) == 0:
    print("❌ Error: History too short.")
    exit()

# ==========================================
# 5. TRAIN (DEEP AGGRESSIVE NETWORK)
# ==========================================
model = Sequential()
# Input shape: (time_step, 5 features)
model.add(Bidirectional(LSTM(128, return_sequences=True), input_shape=(time_step, 5)))
model.add(Dropout(0.1))  # Low dropout
model.add(LSTM(64, return_sequences=False))
model.add(Dropout(0.1))
model.add(Dense(forecast_days))

model.compile(optimizer='adam', loss='mean_squared_error')
early_stop = EarlyStopping(monitor='loss', patience=15, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5)

print(f"\n🧠 Training AI (Correlating Stock + Market + Sector)...")
model.fit(X, y, epochs=50, batch_size=32, callbacks=[early_stop, reduce_lr], verbose=0)
print("✅ Training Complete.")

# ==========================================
# 6. PREDICT & VERIFY
# ==========================================
last_chunk = train_data[-time_step:].reshape(1, time_step, 5)
future_pred_scaled = model.predict(last_chunk)

# Inverse Scale (Trick for 5 columns)
dummy_matrix = np.zeros((forecast_days, 5))
dummy_matrix[:, 0] = future_pred_scaled[0]
predicted_prices = scaler.inverse_transform(dummy_matrix)[:, 0]

# Actual Data
actual_prices_scaled = test_data[:forecast_days]
actual_prices = scaler.inverse_transform(actual_prices_scaled)[:, 0]
dates = df.index[cutoff_idx:][:len(actual_prices)]

compare_len = min(len(actual_prices), len(predicted_prices))
final_pred = predicted_prices[:compare_len]
final_actual = actual_prices[:compare_len]
final_dates = dates[:compare_len]

# ==========================================
# 7. FUNDAMENTAL SAFETY CHECK (PE RATIO)
# ==========================================
# We fetch this LIVE because it doesn't need to go into the LSTM history
print("\n📊 Checking Fundamentals (PE Ratio)...")
try:
    pe_ratio = stock_obj.info.get('trailingPE', None)
except:
    pe_ratio = None

fundamental_warning = ""
if pe_ratio:
    print(f"   Current PE Ratio: {pe_ratio:.2f}")
    if pe_ratio > 80:
        fundamental_warning = "⚠️ HIGH RISK: Stock is extremely expensive (PE > 80)."
    elif pe_ratio < 15:
        fundamental_warning = "✅ VALUE BUY: Stock is cheap (PE < 15)."
    else:
        fundamental_warning = "ℹ️ FAIR VALUE: PE is moderate."
else:
    fundamental_warning = "ℹ️ PE Ratio Unavailable (Data hidden by Yahoo)."

# ==========================================
# 8. FINAL REPORT
# ==========================================
print("\n==========================================================================")
print(f"📊 GRANDMASTER VERIFICATION: {stock_symbol}")
print(f"   {fundamental_warning}")
print("==========================================================================")
print(f"{'DATE':<12} | {'PREDICTED':<10} | {'ACTUAL':<10} | {'DIFF':<10} | {'STATUS'}")
print("-" * 75)

for i in range(compare_len):
    date_str = final_dates[i].strftime("%d-%b")
    pred = final_pred[i]
    act = final_actual[i]
    diff = pred - act

    if abs(diff) < (act * 0.02):
        status = "✅ PERFECT"
    elif abs(diff) < (act * 0.05):
        status = "⚠️ GOOD"
    else:
        status = "❌ OFF"

    print(f"{date_str:<12} | ₹{pred:<9.2f} | ₹{act:<9.2f} | {diff:<+9.2f}  | {status}")

print("--------------------------------------------------------------------------")

plt.figure(figsize=(10, 5))
plt.plot(final_dates, final_actual, marker='o', color='green', label='ACTUAL Reality', linewidth=2)
plt.plot(final_dates, final_pred, marker='x', color='red', linestyle='--', label='AI Prediction')
plt.title(f"Grandmaster Test: {stock_symbol} + Sector + Market")
plt.legend()
plt.grid(True)
plt.show()
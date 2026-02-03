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
from datetime import timedelta, date

# Lock Randomness
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("--------------------------------------------------")
print("   🔮 LIVE FUTURE PREDICTOR (v13.0)               ")
print("   (Generating Forecast for Tomorrow onwards)     ")
print("--------------------------------------------------")

# ==========================================
# 1. SETUP & MAPPING
# ==========================================
try:
    session = cffi_requests.Session(impersonate="chrome")
except ImportError:
    print("❌ Critical: Run 'pip install curl_cffi'")
    exit()


def get_sector_symbol(stock_symbol):
    sector_map = {
        "TMCV.NS": "^CNXAUTO", "TMPV.NS": "^CNXAUTO", "TATAMOTORS.NS": "^CNXAUTO",
        "MARUTI.NS": "^CNXAUTO", "M&M.NS": "^CNXAUTO",
        "TCS.NS": "^CNXIT", "INFY.NS": "^CNXIT", "WIPRO.NS": "^CNXIT",
        "HDFCBANK.NS": "^NSEBANK", "SBIN.NS": "^NSEBANK", "ICICIBANK.NS": "^NSEBANK",
        "TATASTEEL.NS": "^CNXMETAL", "JINDALSTEL.NS": "^CNXMETAL", "HINDALCO.NS": "^CNXMETAL",
        "RELIANCE.NS": "^CNXENERGY", "ONGC.NS": "^CNXENERGY",
    }
    return sector_map.get(stock_symbol, None)


# ==========================================
# 2. FETCH FULL DATA (NO CUTOFF)
# ==========================================
user_input = input("Enter Stock (e.g. RELIANCE, TATASTEEL): ").strip().upper()
if not (user_input.endswith('.NS') or user_input.endswith('.BO')):
    aliases = {"TATAMOTORS": "TMCV.NS", "ZOMATO": "ZOMATO.NS", "TATASTEEL": "TATASTEEL.NS", "TCS": "TCS.NS"}
    stock_symbol = aliases.get(user_input, user_input + '.NS')
else:
    stock_symbol = user_input

print(f"1️⃣  Fetching Stock: {stock_symbol}...")
stock_obj = yf.Ticker(stock_symbol, session=session)
stock_data = stock_obj.history(period="max")

print(f"2️⃣  Fetching Market Context (Nifty 50)...")
market_data = yf.Ticker("^NSEI", session=session).history(period="max")

sector_symbol = get_sector_symbol(stock_symbol)
sector_data = None
if sector_symbol:
    print(f"3️⃣  Fetching Sector Context ({sector_symbol})...")
    sector_data = yf.Ticker(sector_symbol, session=session).history(period="max")
else:
    print("⚠️ Sector not mapped. Using Market Trend only.")

# Merge Logic
df = pd.merge(stock_data[['Close']], market_data[['Close']], left_index=True, right_index=True,
              suffixes=('_Stock', '_Market'))
if sector_data is not None:
    df = pd.merge(df, sector_data[['Close']], left_index=True, right_index=True)
    df.rename(columns={'Close': 'Close_Sector'}, inplace=True)
else:
    df['Close_Sector'] = df['Close_Market']

print(f"✅ Data Ready: {len(df)} days up to {df.index[-1].date()}")

# ==========================================
# 3. FEATURE ENGINEERING
# ==========================================
df['RSI'] = ta.rsi(df['Close_Stock'], length=14)
df['DayOfWeek'] = df.index.dayofweek
df.dropna(inplace=True)

features = ['Close_Stock', 'Close_Market', 'Close_Sector', 'RSI', 'DayOfWeek']
dataset = df[features].values

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

time_step = 60
forecast_days = 7


# ==========================================
# 4. TRAIN ON ALL DATA (NO SPLIT)
# ==========================================
def create_dataset(dataset, time_step, forecast_days):
    X, Y = [], []
    for i in range(len(dataset) - time_step - forecast_days + 1):
        X.append(dataset[i:(i + time_step)])
        Y.append(dataset[i + time_step: i + time_step + forecast_days, 0])
    return np.array(X), np.array(Y)


X, y = create_dataset(scaled_data, time_step, forecast_days)

model = Sequential()
model.add(Bidirectional(LSTM(128, return_sequences=True), input_shape=(time_step, 5)))
model.add(Dropout(0.1))
model.add(LSTM(64, return_sequences=False))
model.add(Dropout(0.1))
model.add(Dense(forecast_days))

model.compile(optimizer='adam', loss='mean_squared_error')
early_stop = EarlyStopping(monitor='loss', patience=15, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5)

print(f"\n🧠 Training on Full History...")
model.fit(X, y, epochs=50, batch_size=32, callbacks=[early_stop, reduce_lr], verbose=0)
print("✅ Training Complete.")

# ==========================================
# 5. PREDICT THE FUTURE
# ==========================================
# Take the absolute last chunk of data available (Today back to -60 days)
last_chunk = scaled_data[-time_step:].reshape(1, time_step, 5)
future_pred_scaled = model.predict(last_chunk)

# Inverse Scale
dummy_matrix = np.zeros((forecast_days, 5))
dummy_matrix[:, 0] = future_pred_scaled[0]
predicted_prices = scaler.inverse_transform(dummy_matrix)[:, 0]

# ==========================================
# 6. FUNDAMENTAL CHECK
# ==========================================
try:
    pe_ratio = stock_obj.info.get('trailingPE', None)
except:
    pe_ratio = None

fundamental_note = ""
if pe_ratio:
    if pe_ratio > 80:
        fundamental_note = "⚠️ (Overvalued)"
    elif pe_ratio < 15:
        fundamental_note = "✅ (Undervalued)"
    else:
        fundamental_note = "ℹ️ (Fair Value)"

# ==========================================
# 7. LIVE REPORT
# ==========================================
last_close = df['Close_Stock'].iloc[-1]
last_date = df.index[-1].date()

print("\n==================================================")
print(f"🚀 LIVE FORECAST: {stock_symbol}")
print(f"   Last Traded Price: ₹{last_close:.2f} ({last_date})")
print(f"   PE Ratio: {pe_ratio if pe_ratio else 'N/A'} {fundamental_note}")
print("==================================================")
print(f"{'DAY':<10} | {'DATE':<12} | {'PREDICTION':<10} | {'TREND'}")
print("-" * 55)

# Generate Future Dates (Skipping Weekends)
future_dates = []
current_date = last_date
while len(future_dates) < forecast_days:
    current_date += timedelta(days=1)
    if current_date.weekday() < 5:  # 0-4 are Mon-Fri
        future_dates.append(current_date)

for i in range(forecast_days):
    price = predicted_prices[i]
    date_str = future_dates[i].strftime("%d-%b (%a)")

    # Compare with previous day (or last close for first day)
    prev_price = last_close if i == 0 else predicted_prices[i - 1]
    change = price - prev_price
    direction = "🟢 UP" if change > 0 else "🔴 DOWN"

    print(f"Day {i + 1:<5} | {date_str:<12} | ₹{price:<9.2f} | {direction}")

print("==================================================")
print("⚠️ DISCLAIMER: This is an AI Project. Do not trade real money.")
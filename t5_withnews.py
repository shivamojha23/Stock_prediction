# ==========================================
# 0. SYSTEM LOCK & IMPORTS
# ==========================================
import os
import random
import numpy as np
import tensorflow as tf
import pandas as pd
import pandas_ta as ta  # Technical Analysis Library
import yfinance as yf
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from curl_cffi import requests as cffi_requests
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# Lock Randomness for consistent presentation
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Download VADER lexicon for Sentiment Analysis
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

print("--------------------------------------------------")
print("   🚀 MARKET-READY AI PREDICTOR (v8.0)            ")
print("   (Price + RSI + MACD + News + 7-Day Forecast)   ")
print("--------------------------------------------------")

# ==========================================
# 1. ROBUST DATA FETCHING
# ==========================================
try:
    session = cffi_requests.Session(impersonate="chrome")
except ImportError:
    print("❌ Critical: Run 'pip install curl_cffi' to fix Yahoo errors.")
    exit()


def get_live_sentiment(symbol):
    """
    Scans recent news headlines for the stock to get a 'Vibe Check'.
    Returns: 'Positive', 'Negative', or 'Neutral'
    """
    print(f"\n📰 Scanning News for {symbol}...")
    try:
        ticker = yf.Ticker(symbol, session=session)
        news_list = ticker.news
        if not news_list:
            return "Neutral (No News Found)"

        analyzer = SentimentIntensityAnalyzer()
        scores = []

        print(f"   Found {len(news_list)} recent articles.")
        for article in news_list[:5]:  # Analyze top 5 recent news
            title = article.get('title', '')
            score = analyzer.polarity_scores(title)['compound']
            scores.append(score)

        avg_score = np.mean(scores)

        if avg_score > 0.05:
            return "Positive 🟢"
        elif avg_score < -0.05:
            return "Negative 🔴"
        else:
            return "Neutral 🟡"
    except Exception as e:
        print(f"⚠️ News scan failed: {e}")
        return "Neutral (Error)"


# Input Logic
user_input = input("Enter Stock (e.g. RELIANCE, ZOMATO): ").strip().upper()
if user_input.endswith('.NS') or user_input.endswith('.BO'):
    stock_symbol = user_input
else:
    # Quick fix for common names
    aliases = {"TATAMOTORS": "TMCV.NS", "ZOMATO": "ZOMATO.NS", "RELIANCE": "RELIANCE.NS"}
    stock_symbol = aliases.get(user_input, user_input + '.NS')

print(f"🔍 Fetching Data for {stock_symbol}...")
csv_filename = f"{stock_symbol}_v8.csv"

# Download Data
data = pd.DataFrame()
try:
    ticker_obj = yf.Ticker(stock_symbol, session=session)
    data = ticker_obj.history(period="max")
    if len(data) > 0:
        data.to_csv(csv_filename)
        print(f"✅ Downloaded {len(data)} days of data.")
    else:
        raise ValueError("No data")
except:
    if os.path.exists(csv_filename):
        data = pd.read_csv(csv_filename, index_col=0, parse_dates=True)
        print("✅ Loaded from backup.")
    else:
        print("❌ Error: No internet and no backup file.")
        exit()

# ==========================================
# 2. FEATURE ENGINEERING (The "Market Brain")
# ==========================================
# Instead of just Price, we feed the AI 3 things:
# 1. Close Price
# 2. RSI (Is it overbought?)
# 3. MACD (Is momentum shifting?)

# Calculate Indicators using pandas_ta
data['RSI'] = ta.rsi(data['Close'], length=14)
macd = ta.macd(data['Close'], fast=12, slow=26, signal=9)
data['MACD'] = macd['MACD_12_26_9']

# Drop NaN values created by indicators (first 26 days)
data.dropna(inplace=True)

# Select Features for Training
# We use [Close, RSI, MACD] as input features
features = ['Close', 'RSI', 'MACD']
dataset = data[features].values

# Scale Data (0 to 1)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# Smart Lookback
time_step = 30 if len(scaled_data) < 500 else 60
print(f"⚙️  Model Config: Lookback={time_step} days | Predicting Next 7 Days")


# ==========================================
# 3. PREPARE 7-DAY TARGETS
# ==========================================
def create_multistep_dataset(dataset, time_step, forecast_days=7):
    X, Y = [], []
    for i in range(len(dataset) - time_step - forecast_days + 1):
        X.append(dataset[i:(i + time_step)])  # Input: Past 'time_step' days (all features)
        Y.append(dataset[i + time_step: i + time_step + forecast_days, 0])  # Output: Next 7 days (Only Price)
    return np.array(X), np.array(Y)


forecast_days = 7
X, y = create_multistep_dataset(scaled_data, time_step, forecast_days)

if len(X) == 0:
    print("❌ Not enough data for 7-day forecast.")
    exit()

# Split Train/Test
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# ==========================================
# 4. BUILD MULTI-STEP MODEL
# ==========================================
model = Sequential()
# Input shape: (time_step, 3) because we have 3 features (Price, RSI, MACD)
model.add(Bidirectional(LSTM(100, return_sequences=True), input_shape=(time_step, 3)))
model.add(Dropout(0.3))
model.add(LSTM(50, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(forecast_days))  # Output layer has 7 neurons (one for each future day)

model.compile(optimizer='adam', loss='mean_squared_error')

# Train
early_stop = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5)

print("🧠 Training Neural Network (with Technical Indicators)...")
model.fit(X_train, y_train, epochs=40, batch_size=32, callbacks=[early_stop, reduce_lr], verbose=1)

# ==========================================
# 5. PREDICT NEXT 7 DAYS
# ==========================================
# Get the most recent data chunk (last 'time_step' days)
last_chunk = scaled_data[-time_step:]
last_chunk = last_chunk.reshape(1, time_step, 3)  # Reshape for model

# Predict
future_pred_scaled = model.predict(last_chunk)  # Shape: (1, 7)

# We need to inverse scale.
# Since scaler expects 3 columns [Close, RSI, MACD], but we only have 1 [Close],
# We create a dummy matrix to trick the scaler.
dummy_matrix = np.zeros((forecast_days, 3))
dummy_matrix[:, 0] = future_pred_scaled[0]  # Put predicted prices in first column
future_prices = scaler.inverse_transform(dummy_matrix)[:, 0]

# Get current price
current_price = data['Close'].iloc[-1]

# ==========================================
# 6. MARKET REPORT & VALIDATION
# ==========================================
sentiment = get_live_sentiment(stock_symbol)

print("\n==================================================")
print(f"📅 7-DAY FORECAST REPORT: {stock_symbol}")
print("==================================================")
print(f"Current Price:   ₹{current_price:.2f}")
print(f"News Sentiment:  {sentiment}")
print("--------------------------------------------------")
print("Day |  Predicted Price  |  Status")
print("----|-------------------|----------")

trend = []
for i, price in enumerate(future_prices):
    day_num = i + 1
    # Simple logic: Is it higher than current?
    status = "UP 🟢" if price > current_price else "DOWN 🔴"
    trend.append(price)
    print(f"Day {day_num} |  ₹{price:.2f}          |  {status}")

# Final Analysis
avg_forecast = np.mean(future_prices)
net_change = avg_forecast - current_price

print("--------------------------------------------------")
print("🤖 AI FINAL VERDICT:")

if net_change > 0:
    if "Negative" in sentiment:
        print("⚠️ CONFLICT: AI predicts UP, but News is NEGATIVE.")
        print("   -> Recommendation: CAUTION / WAIT")
    else:
        print("🚀 STRONG BUY: Technicals and News align for growth.")
else:
    if "Positive" in sentiment:
        print("⚠️ CONFLICT: AI predicts DOWN, but News is POSITIVE.")
        print("   -> Recommendation: HOLD / DO NOT SHORT")
    else:
        print("🔴 STRONG SELL: Technicals and News agree on drop.")

print("==================================================")

# Plot
days = [f"Day {i + 1}" for i in range(forecast_days)]
plt.figure(figsize=(10, 5))
plt.plot(days, future_prices, marker='o', color='purple', label='AI Forecast (7 Days)')
plt.axhline(y=current_price, color='gray', linestyle='--', label='Current Price')
plt.title(f"{stock_symbol} - Next 7 Days Prediction")
plt.legend()
plt.grid(True)
plt.show()
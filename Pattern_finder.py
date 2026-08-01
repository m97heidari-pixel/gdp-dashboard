import yfinance as yf
import pandas as pd
import numpy as np
from collections import defaultdict

# ------------------- ۱. دریافت داده -------------------
def get_data(symbol="EURUSD=X", years=10):
    end = pd.Timestamp.today()
    start = end - pd.DateOffset(years=years)
    df = yf.download(symbol, start=start, end=end, interval="1d", progress=False)
    if df.empty:
        raise ValueError("داده‌ای دریافت نشد. لطفاً اتصال اینترنت را بررسی کنید یا از فایل CSV استفاده کنید.")
    df.columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    df = df.drop(columns=["Adj Close"])
    df.index = pd.to_datetime(df.index)
    return df

# ------------------- ۲. استخراج ویژگی‌های هر کندل -------------------
def extract_features(df):
    o = df['Open'].values
    h = df['High'].values
    l = df['Low'].values
    c = df['Close'].values
    hl_range = h - l

    body = np.abs(c - o) / (hl_range + 1e-10)
    upper_wick = (h - np.maximum(c, o)) / (hl_range + 1e-10)
    lower_wick = (np.minimum(c, o) - l) / (hl_range + 1e-10)
    direction = np.where(c > o, 1, 0)   # 1 = صعودی, 0 = نزولی
    position = (c - l) / (hl_range + 1e-10)
    range_ratio = hl_range / c

    features = np.column_stack([body, upper_wick, lower_wick, position, range_ratio, direction])
    return features

# ------------------- ۳. کوانتیزه کردن (دسته‌بندی) -------------------
def quantize_features(features, bins=3):
    q = np.zeros_like(features, dtype=np.int32)
    for col in range(5):  # ستون‌های 0 تا 4
        data = features[:, col]
        min_val, max_val = data.min(), data.max()
        if max_val - min_val < 1e-10:
            q[:, col] = 0
        else:
            edges = np.linspace(min_val, max_val, bins+1)
            q[:, col] = np.digitize(data, edges[1:-1])
    q[:, 5] = features[:, 5].astype(np.int32)  # direction
    return q

def encode_candle(q_row, bins=3):
    # هر کندل را به یک عدد یکتا تبدیل می‌کند
    code = q_row[5] * (bins**5)
    for i in range(5):
        code += q_row[i] * (bins**i)
    return code

# ------------------- ۴. برچسب‌گذاری نتیجه آینده -------------------
def label_outcomes(df, horizon=5, target_pct=0.01):
    closes = df['Close'].values
    highs = df['High'].values
    n = len(df)
    labels = np.zeros(n, dtype=np.int8)
    for i in range(n - horizon):
        entry = closes[i]
        target = entry * (1 + target_pct)
        if highs[i+1:i+horizon+1].max() >= target:
            labels[i] = 1
    return labels

# ------------------- ۵. اسکن الگوها -------------------
def scan_patterns(q_matrix, labels, pattern_len=3, horizon=5):
    n = len(q_matrix)
    candle_codes = np.array([encode_candle(q_matrix[i]) for i in range(n)])
    pattern_stats = defaultdict(lambda: [0, 0])  # [total, wins]

    for i in range(n - pattern_len - horizon + 1):
        pat = tuple(candle_codes[i:i+pattern_len])
        lbl = labels[i + pattern_len - 1]
        pattern_stats[pat][0] += 1
        pattern_stats[pat][1] += lbl

    return pattern_stats

# ------------------- ۶. فیلتر و نمایش -------------------
def filter_and_show(pattern_stats, min_samples=20, min_winrate=0.7):
    results = []
    for pat, (total, wins) in pattern_stats.items():
        if total >= min_samples:
            wr = wins / total
            if wr >= min_winrate:
                results.append((pat, total, wins, wr))
    if not results:
        print("هیچ الگویی با این شرایط پیدا نشد. min_samples یا min_winrate را کاهش دهید.")
        return None
    results.sort(key=lambda x: x[3], reverse=True)
    print(f"\n✅ {len(results)} الگو با وین‌ریت ≥ {min_winrate:.0%} و حداقل {min_samples} تکرار:\n")
    df = pd.DataFrame(results, columns=['الگو (کد)', 'تعداد تکرار', 'تعداد برنده', 'وین‌ریت'])
    print(df.to_string(index=False))
    return results

# ------------------- ۷. بک‌تست ساده برای بهترین الگو -------------------
def simple_backtest(df, q_matrix, best_pattern, pattern_len=3, horizon=5, tp=0.01):
    n = len(df)
    candle_codes = np.array([encode_candle(q_matrix[i]) for i in range(n)])
    closes = df['Close'].values
    highs = df['High'].values

    trades = []
    for i in range(n - pattern_len - horizon):
        if tuple(candle_codes[i:i+pattern_len]) == best_pattern:
            entry_idx = i + pattern_len
            entry_price = closes[entry_idx]
            target_price = entry_price * (1 + tp)
            future_high = highs[entry_idx+1:entry_idx+horizon+1].max()
            if future_high >= target_price:
                trades.append(1)  # برنده
            else:
                trades.append(0)  # بازنده

    if trades:
        wr = np.mean(trades)
        print(f"\n📊 بک‌تست بهترین الگو:")
        print(f"   تعداد معاملات: {len(trades)}")
        print(f"   تعداد برنده: {sum(trades)}")
        print(f"   وین‌ریت واقعی: {wr:.2%}")
    else:
        print("معامله‌ای برای این الگو در داده‌ها یافت نشد.")

# ------------------- اجرای اصلی -------------------
if __name__ == "__main__":
    print("📥 دریافت داده‌های EUR/USD روزانه (۱۰ سال)...")
    df = get_data()
    print(f"✅ {len(df)} کندل دریافت شد.")

    # پارامترها (می‌توانید تغییر دهید)
    PATTERN_LENGTH = 3      # طول الگو (تعداد کندل)
    HORIZON = 5             # چند کندل بعد بررسی شود
    TARGET_PROFIT = 0.01    # ۱٪ سود
    MIN_SAMPLES = 20
    MIN_WINRATE = 0.7

    print("⚙️  استخراج ویژگی‌ها...")
    feat = extract_features(df)
    q_feat = quantize_features(feat, bins=3)
    labels = label_outcomes(df, HORIZON, TARGET_PROFIT)

    print("🔍 اسکن الگوها...")
    stats = scan_patterns(q_feat, labels, PATTERN_LENGTH, HORIZON)
    best = filter_and_show(stats, MIN_SAMPLES, MIN_WINRATE)

    if best:
        top_pattern = best[0][0]
        simple_backtest(df, q_feat, top_pattern, PATTERN_LENGTH, HORIZON, TARGET_PROFIT)

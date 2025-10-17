#!/usr/bin/env python3
"""
gue.py
Detect Elliott Wave patterns on Weekly, Daily, and 15-min data.
Generates clear trading signals AND Options Spread Analysis.
"""

import argparse
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.signal import argrelextrema
import matplotlib.pyplot as plt

# ---------------------------
# Data fetch & prep
# ---------------------------
def fetch_data(ticker, period="2y", interval="1d"):
    df = yf.download(ticker, period=period, interval=interval, progress=False)
    if df.empty:
        raise RuntimeError(f"No data for {ticker}")
    df = df[['Open','High','Low','Close','Volume']].dropna()
    return df

def resample_df(df, rule):
    o = df['Open'].resample(rule).first()
    h = df['High'].resample(rule).max()
    l = df['Low'].resample(rule).min()
    c = df['Close'].resample(rule).last()
    v = df['Volume'].resample(rule).sum()
    res = pd.concat([o,h,l,c,v], axis=1)
    res.columns = ['Open','High','Low','Close','Volume']
    res.dropna(inplace=True)
    return res

def find_swings(series, order=3):
    arr = series.values
    maxima_idx = argrelextrema(arr, np.greater_equal, order=order)[0]
    minima_idx = argrelextrema(arr, np.less_equal, order=order)[0]
    swings = []
    for i in maxima_idx:
        swings.append((i, 'high', arr[i]))
    for i in minima_idx:
        swings.append((i, 'low', arr[i]))
    swings.sort(key=lambda x: x[0])
    return swings

# ---------------------------
# Elliott helpers
# ---------------------------
def fib_extension_levels(a, b, c):
    base = b - a
    proj = {}
    for k in [1.0, 1.272, 1.618, 2.0]:
        proj[f"{k*100:.0f}%"] = c + k * base
    return proj

def build_candidates_from_swings(swings, prices):
    candidates = []
    for i in range(len(swings) - 4):
        seq = swings[i:i+5]
        types = [s[1] for s in seq]
        ok = all(types[j] != types[j+1] for j in range(4))
        if not ok:
            continue
        pts = [prices.iloc[s[0]] for s in seq]
        idxs = [s[0] for s in seq]
        candidates.append({'swings': seq,'idxs': idxs,'points': pts})
    return candidates

def score_candidate(candidate):
    pts = [float(x) for x in candidate['points']]
    p1, p2, p3, p4, p5 = pts
    score = 0
    reasons = []
    w1, w2, w3, w4 = p2-p1, p3-p2, p4-p3, p5-p4
    trend = np.sign(w1) if w1 != 0 else 1
    if np.sign(w3) == trend: score += 10
    else: reasons.append("Wave3 dir mismatch"); score -= 5
    retrace2 = abs(w2)/abs(w1) if w1!=0 else 0
    if retrace2 <= 1.0: score += 4
    else: reasons.append("Wave2 retraced >100%"); score -= 20
    if abs(w3) >= abs(w1): score += 6
    if abs(abs(w3)/abs(w1) - 1.618) < 0.2: score += 6
    if abs(w3) < min(abs(w1), abs(w4)): reasons.append("Wave3 shortest"); score -= 5
    return score, reasons

def detect_elliott(df, degree_label="Daily", swing_order=3):
    close = df['Close']
    swings = find_swings(close, order=swing_order)
    prices = close.reset_index(drop=True)
    if len(swings) < 5:
        return {'error': 'Not enough swings detected', 'degree': degree_label}
    candidates = build_candidates_from_swings(swings, prices)
    scored = []
    for c in candidates:
        sc, reasons = score_candidate(c)
        c['score'], c['reasons'] = sc, reasons
        scored.append(c)
    if not scored:
        return {'error': 'No valid candidates', 'degree': degree_label}
    top = sorted(scored, key=lambda x: x['score'], reverse=True)[0]
    pts, idxs = top['points'], top['idxs']
    pts = [float(x) for x in pts]  # force floats
    p1,p2,p3,p4,p5 = pts
    in_progress = (idxs[-1] >= len(prices)-1)
    try:
        extensions = fib_extension_levels(pts[0], pts[2], pts[3])
    except: extensions = {}
    if p2 > p1:
        invalidation = p3 if p3 < p1 else p1 - abs(p2-p1)*0.05
    else:
        invalidation = p3 if p3 > p1 else p1 + abs(p2-p1)*0.05
    return {
        'degree': degree_label,
        'top_score': top['score'],
        'points': pts,
        'swings': top['swings'],
        'in_progress': in_progress,
        'extensions': extensions,
        'invalidation': invalidation,
        'confidence': max(0, min(100, 50+top['score']))
    }

# ---------------------------
# Signal & Option Analysis
# ---------------------------
def generate_clear_signal(det):
    if 'error' in det:
        return f"[{det['degree']}] ❌ {det['error']}"
    pts = det['points']
    p1,p2,p3,p4,p5 = pts
    trend = "UPTREND" if (p2-p1) > 0 else "DOWNTREND"
    if det['in_progress']:
        current_wave = "Wave 5 (final impulse)" if trend=="UPTREND" else "Wave C (correction)"
    else:
        current_wave = "Completed Wave 5" if trend=="UPTREND" else "Completed Wave C"
    wave_start = p4
    targets = " / ".join([f"{k}: {v:.2f}" for k,v in det['extensions'].items()]) or "No clear targets"
    stop_level = det['invalidation']
    bias = f"Stay LONG while above {stop_level:.2f}" if trend=="UPTREND" else f"Stay SHORT while below {stop_level:.2f}"
    return f"""
📢 CLEAR SIGNAL ({det['degree']}):
➡️ Current Trend: **{trend}**
➡️ Wave in Progress: **{current_wave}**
➡️ Start of Current Wave: {wave_start:.2f}
➡️ Projected Completion Targets: {targets}
➡️ Invalidation Level (stop): {stop_level:.2f}
✅ Bias: {bias}
"""

def generate_option_analysis(det, spot_price):
    if 'error' in det:
        return ""
    pts = det['points']
    p1,p2,p3,p4,p5 = pts
    trend = "UPTREND" if (p2-p1) > 0 else "DOWNTREND"
    wave_status = "in progress" if det['in_progress'] else "completed"
    targets = list(det['extensions'].values())
    if not targets: return ""
    tgt_zone = f"{min(targets):.0f}–{max(targets):.0f}"
    analysis = "\n📊 OPTIONS SPREAD ANALYSIS ({}):\n".format(det['degree'])
    if trend=="UPTREND" and "Completed" in generate_clear_signal(det):
        analysis += f"- Wave 5 has {wave_status} → trend stretched, risk of reversal.\n"
        analysis += f"- Market likely to consolidate/reverse near {tgt_zone}.\n"
        analysis += f"- Suggested Strategies:\n"
        analysis += f"   🔸 Bear Call Spread → Sell {int(max(targets))} CE / Buy {int(max(targets)+200)} CE\n"
        analysis += f"   🔸 Iron Condor → Sell {int(max(targets))} CE, Buy {int(max(targets)+200)} CE + Sell {int(min(targets))} PE, Buy {int(min(targets)-200)} PE\n"
    elif trend=="UPTREND":
        analysis += f"- Strong wave {wave_status} → directional bullish.\n"
        analysis += f"- Suggested Strategy: Bull Call Spread near {tgt_zone}.\n"
    else:
        analysis += f"- Downtrend wave {wave_status}.\n"
        analysis += f"- Suggested Strategy: Bear Put Spread or Bear Call Spread above {tgt_zone}.\n"
    return analysis

def plot_with_swings(df, detection, title="Elliott detection"):
    """Plot chart with swing points and Fibonacci targets"""
    close = df['Close'].reset_index(drop=True)
    x = np.arange(len(close))
    plt.figure(figsize=(12,5))
    plt.plot(x, close, label='Close')
    if 'swings' in detection:
        for (idx, typ, price) in detection['swings']:
            price = float(price)  # ensure numeric
            color = 'g' if typ=='low' else 'r'
            marker = 'v' if typ=='low' else '^'
            plt.scatter(idx, price, c=color, marker=marker, s=80)
            plt.text(idx, price, f"{price:.2f}", fontsize=8)
    for name,val in detection.get('extensions',{}).items():
        plt.hlines(val, 0, len(close)-1, linestyle='--', label=f"{name} {val:.2f}")
    plt.title(title)
    plt.legend()
    plt.show()

def generate_clear_signal(det):
    if 'error' in det:
        return f"[{det['degree']}] ❌ {det['error']}"
    pts = det['points']
    p1,p2,p3,p4,p5 = pts
    trend = "UPTREND" if (p2-p1) > 0 else "DOWNTREND"
    if det['in_progress']:
        current_wave = "Wave 5 (final impulse)" if trend=="UPTREND" else "Wave C (correction)"
    else:
        current_wave = "Completed Wave 5" if trend=="UPTREND" else "Completed Wave C"
    wave_start = p4
    targets = " / ".join([f"{k}: {v:.2f}" for k,v in det['extensions'].items()]) or "No clear targets"
    stop_level = det['invalidation']
    bias = f"Stay LONG while above {stop_level:.2f}" if trend=="UPTREND" else f"Stay SHORT while below {stop_level:.2f}"

    # 🔥 Add reversal watch levels
    reversal_watch = ""
    if trend == "UPTREND":
        reversal_watch = f"Reversal Watch below {wave_start:.2f} → Bearish Confirmation below {stop_level:.2f}"
    else:
        reversal_watch = f"Reversal Watch above {wave_start:.2f} → Bullish Confirmation above {stop_level:.2f}"

    return f"""
📢 CLEAR SIGNAL ({det['degree']}):
➡️ Current Trend: **{trend}**
➡️ Wave in Progress: **{current_wave}**
➡️ Start of Current Wave: {wave_start:.2f}
➡️ Projected Completion Targets: {targets}
➡️ Invalidation Level (stop): {stop_level:.2f}
✅ Bias: {bias}
⚠️ {reversal_watch}
"""



# ---------------------------
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ticker', required=True, help='Ticker symbol (eg: ^NSEI)')
    parser.add_argument('--period', default='2y', help='History period for Daily/Weekly')
    parser.add_argument('--swing_order', type=int, default=5, help='Swing sensitivity')
    parser.add_argument('--plot', action='store_true', help='Plot Daily swings')
    args = parser.parse_args()

    print(f"Fetching {args.ticker} ...")
    df_daily = fetch_data(args.ticker, period=args.period, interval='1d')
    df_weekly = resample_df(df_daily, 'W')
    df_intraday = fetch_data(args.ticker, period="5d", interval="15m")

    weekly_det = detect_elliott(df_weekly, "Weekly", swing_order=args.swing_order)
    daily_det  = detect_elliott(df_daily,  "Daily",  swing_order=max(3,args.swing_order//2))
    intra_det  = detect_elliott(df_intraday,"15-min", swing_order=2)

    spot_price = df_daily['Close'].iloc[-1]

    print(generate_clear_signal(weekly_det))
    print(generate_clear_signal(daily_det))
    print(generate_option_analysis(daily_det, spot_price))
    print(generate_clear_signal(intra_det))
    print(generate_option_analysis(intra_det, spot_price))

    if args.plot and 'error' not in daily_det:
        plot_with_swings(df_daily, daily_det, title=f"{args.ticker} Daily Elliott")

if __name__ == "__main__":
    main()

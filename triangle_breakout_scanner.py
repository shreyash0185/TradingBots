"""
triangle_breakout_scanner.py

Library of functions for detecting Triangle Breakout patterns,
building trade setups, and backtesting.
"""

import numpy as np
import pandas as pd
from scipy import stats

# -----------------------
# Helpers
# -----------------------
def rolling_extrema(df, window=5):
    """Find local highs and lows."""
    highs = df['high'].rolling(window=window, center=True).apply(
        lambda x: np.argmax(x) == len(x)//2
    ).fillna(0).astype(bool)

    lows = df['low'].rolling(window=window, center=True).apply(
        lambda x: np.argmin(x) == len(x)//2
    ).fillna(0).astype(bool)

    return highs, lows


def linear_fit(x, y):
    """Fit line y = m*x + b using least squares."""
    if len(x) < 2:
        return None, None
    slope, intercept, _, _, _ = stats.linregress(x, y)
    return slope, intercept


# -----------------------
# Triangle detection
# -----------------------
def detect_triangle(df, lookback=60, min_points=3, max_width_bars=60, extremum_window=7):
    if len(df) < extremum_window:
        return None

    window_df = df.iloc[-lookback:].copy().reset_index(drop=False)
    window_df['idx'] = np.arange(len(window_df))

    highs_mask, lows_mask = rolling_extrema(window_df, window=extremum_window)
    window_df['is_high'] = highs_mask.values
    window_df['is_low'] = lows_mask.values

    swing_highs = window_df[window_df['is_high']]
    swing_lows = window_df[window_df['is_low']]

    if len(swing_highs) < min_points or len(swing_lows) < min_points:
        return None

    xh, yh = swing_highs['idx'].to_numpy(), swing_highs['high'].to_numpy()
    xl, yl = swing_lows['idx'].to_numpy(), swing_lows['low'].to_numpy()

    mh, bh = linear_fit(xh, yh)
    ml, bl = linear_fit(xl, yl)

    if mh is None or ml is None:
        return None

    first_idx, last_idx = min(xh.min(), xl.min()), max(xh.max(), xl.max())
    width = last_idx - first_idx
    if width > max_width_bars:
        return None

    return {
        'swing_highs': swing_highs[['Date', 'idx', 'high']].to_dict('records'),
        'swing_lows': swing_lows[['Date', 'idx', 'low']].to_dict('records'),
        'mh': mh, 'bh': bh, 'ml': ml, 'bl': bl,
        'width': width,
        'window_df': window_df
    }


# -----------------------
# Breakout detection
# -----------------------
def detect_breakout_and_build_trade(df, pattern,
                                    breakout_buffer=0.002,
                                    atr_multiplier_sl=1.0,
                                    atr_multiplier_target=2.0):
    window_df = pattern['window_df'].copy()
    mh, bh = pattern['mh'], pattern['bh']
    ml, bl = pattern['ml'], pattern['bl']

    # --- ATR calculation (bulletproof) ---
    try:
        high = df['high'].astype(float)
        low = df['low'].astype(float)
        close = df['close'].astype(float)

        tr1 = (high - low).to_frame("tr1")
        tr2 = (high - close.shift()).abs().to_frame("tr2")
        tr3 = (low - close.shift()).abs().to_frame("tr3")

        tr = pd.concat([tr1, tr2, tr3], axis=1).reindex(df.index)

        if len(tr) < 15 or tr.isnull().all().all():
            return []   # skip if not enough data

        atr = tr.max(axis=1).rolling(14, min_periods=1).mean().iloc[-1]
    except Exception as e:
        print(f"  ATR calc failed, skipping: {e}")
        return []

    recent = window_df.copy()
    recent['resistance'] = recent['idx'] * mh + bh
    recent['support'] = recent['idx'] * ml + bl

    last_row = recent.iloc[-1]
    last_close = last_row['close']
    buffer_amt = breakout_buffer * last_close

    long_break = last_close > (last_row['resistance'] + buffer_amt)
    short_break = last_close < (last_row['support'] - buffer_amt)

    trades = []
    if long_break:
        sl = min([r['low'] for r in pattern['swing_lows']]) if pattern['swing_lows'] else last_close - atr
        target = last_close + max(recent['high'].max() - recent['low'].min(), atr_multiplier_target * atr)
        trades.append({
            'direction': 'long', 'entry': last_close, 'sl': sl,
            'target': target, 'rr': (target - last_close) / max(last_close - sl, 1e-6),
            'score': 70, 'reasons': ['breakout']
        })
    if short_break:
        sl = max([r['high'] for r in pattern['swing_highs']]) if pattern['swing_highs'] else last_close + atr
        target = last_close - max(recent['high'].max() - recent['low'].min(), atr_multiplier_target * atr)
        trades.append({
            'direction': 'short', 'entry': last_close, 'sl': sl,
            'target': target, 'rr': (last_close - target) / max(sl - last_close, 1e-6),
            'score': 70, 'reasons': ['breakout']
        })
    return trades


# -----------------------
# Scanner
# -----------------------
def scan_for_triangle_breakout(df, lookback=120):
    pattern = detect_triangle(df, lookback=lookback)
    if pattern is None:
        return None
    trades = detect_breakout_and_build_trade(df, pattern)
    return trades, pattern


# -----------------------
# Backtest
# -----------------------
def simple_backtest(df, detect_fn, breakout_fn, lookback=120):
    trades = []
    for i in range(lookback, len(df)):
        sub = df.iloc[:i]
        pattern = detect_fn(sub, lookback=lookback)
        if pattern is None:
            continue
        trades_found = breakout_fn(sub, pattern)
        if trades_found:
            for t in trades_found:
                trades.append({
                    'entry_idx': i - 1,
                    'entry_time': df.index[i - 1],
                    'direction': t['direction'],
                    'entry': t['entry'],
                    'sl': t['sl'],
                    'target': t['target'],
                    'score': t['score'],
                    'outcome': 'open'
                })
    return pd.DataFrame(trades)

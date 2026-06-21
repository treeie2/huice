#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
波段选股筛选器 - 缩量回踩5日线后3-5日涨10%策略

功能:
  1. backtest 模式: 给定日期范围回测，统计信号出现次数、成功率、平均涨幅
  2. screen 模式: 实时扫描当前符合"缩量回踩5日线"形态的个股，带评分

数据源: akshare (Sina, stock_zh_a_daily)
股票池: 沪深300 + 中证500 成分股
计算: 纯 numpy/pandas，不依赖 talib

用法:
  python band_screener.py [result_mode] [mode] [start_date] [end_date]
  - result_mode: notify | display_only | auto (默认 notify)
  - mode: backtest | screen (默认 screen)
  - start_date: 回测起始日期 YYYYMMDD (默认 20250101, 仅 backtest)
  - end_date: 回测/筛选截止日期 YYYYMMDD (默认今天)
"""

import asyncio
import sys
import os
import json
import time
import sqlite3
import traceback
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from codeact_sdk import CodeActSDK

# ==================== 参数区 ====================
RESULT_MODE = sys.argv[1] if len(sys.argv) > 1 else "notify"
MODE = sys.argv[2] if len(sys.argv) > 2 else "screen"        # backtest / screen
START_DATE = sys.argv[3] if len(sys.argv) > 3 else "20250101"  # 回测起始
END_DATE = sys.argv[4] if len(sys.argv) > 4 else datetime.now().strftime("%Y%m%d")

OUTPUT_DIR = "./codeact/output"
CACHE_DB = os.path.join(OUTPUT_DIR, "band_screener_cache.db")
STATE_DB = os.path.join(OUTPUT_DIR, "band_screener_state.db")

print(f"[参数] result_mode={RESULT_MODE}, mode={MODE}, start={START_DATE}, end={END_DATE}")

# ==================== 筛选配置 ====================
CONFIG = {
    "min_avg_amount": 1e8,          # 近20日日均成交额 >= 1亿
    "min_avg_volume": 500000,       # 近20日日均成交量 >= 50万股
    "require_ma20_up": True,        # 20日线必须向上
    "require_bullish_alignment": True,  # 要求5>10>20多头排列
    "min_amplitude_20d": 0.15,      # 近20日振幅 >= 15%
    "max_amplitude_20d": 0.50,      # 近20日振幅 <= 50%
    "min_daily_volatility": 0.015,  # 日均波动 >= 1.5%
    "max_daily_volatility": 0.06,   # 日均波动 <= 6%
    "max_ma5_ma10_gap": 0.08,       # 5-10日线间距 <= 8%
    "max_ma10_ma20_gap": 0.12,      # 10-20日线间距 <= 12%
    "vol_shrink_ratio": 0.70,       # 缩量至5日均量70%以下
    "pullback_tolerance": 1.02,     # 回踩5日线容差2%
    "band_min_rise": 0.08,          # 波段涨幅 >= 8%
    "band_max_drawdown": 0.05,      # 波段内最大回撤 <= 5%
    "target_rise": 0.10,            # 目标涨幅10%
    "target_days_min": 3,           # 最少3日达标
    "target_days_max": 5,           # 最多5日达标
    "min_score": 60,                # 最低评分阈值
}

# ==================== 工具函数 ====================

def code_to_sina_symbol(code: str) -> str:
    """纯数字股票代码转 Sina 格式: 600519 -> sh600519, 000001 -> sz000001"""
    code = str(code).strip().zfill(6)
    if code.startswith(("6", "9")):
        return f"sh{code}"
    else:
        return f"sz{code}"


def compute_sma(series: np.ndarray, period: int) -> np.ndarray:
    """手动计算简单移动平均线"""
    if len(series) < period:
        return np.full(len(series), np.nan)
    result = np.full(len(series), np.nan)
    cumsum = np.cumsum(series)
    cumsum = np.insert(cumsum, 0, 0)
    result[period - 1:] = (cumsum[period:] - cumsum[:-period]) / period
    return result


def compute_ma_angle(ma_values: np.ndarray, period: int = 5) -> float:
    """计算均线角度（度），正值表示向上，None 表示无法计算"""
    tail = ma_values[-period:]
    if len(tail) < period or np.any(np.isnan(tail)):
        return None
    x = np.arange(period, dtype=float)
    y = tail.astype(float)
    slope = np.polyfit(x, y, 1)[0]
    angle = np.degrees(np.arctan(slope / y.mean() * 100))
    return angle


def check_volume_pattern(close_prices: np.ndarray, volumes: np.ndarray, lookback: int = 20) -> float:
    """检查量价配合：上涨放量、回踩缩量，返回 0-100 评分"""
    if len(close_prices) < lookback + 1 or len(volumes) < lookback + 1:
        return 50.0

    scores = []
    vol_ma5 = pd.Series(volumes).rolling(window=5, min_periods=5).mean().values

    for i in range(max(5, len(close_prices) - lookback), len(close_prices)):
        if i < 1 or np.isnan(vol_ma5[i]):
            continue
        daily_return = (close_prices[i] - close_prices[i - 1]) / close_prices[i - 1]
        daily_vol = volumes[i]
        avg_vol = vol_ma5[i]

        if avg_vol <= 0:
            continue

        if daily_return > 0.02:  # 上涨日
            scores.append(1.0 if daily_vol > avg_vol * 1.1 else -0.5)
        elif daily_return < -0.01:  # 下跌日
            scores.append(1.0 if daily_vol < avg_vol * 0.8 else -0.5)

    if not scores:
        return 50.0
    score = (sum(scores) / len(scores) + 1) * 50
    return max(0, min(100, score))


def check_recent_band_gene(close_prices: np.ndarray, volumes: np.ndarray, lookback: int = 60) -> tuple:
    """检查近lookback天是否有健康的波段走势，返回 (has_band, band_detail)"""
    if len(close_prices) < lookback:
        return False, {}

    hist_close = close_prices[-lookback:]
    hist_vol = volumes[-lookback:]
    bands = []
    i = 0

    while i < len(hist_close) - 10:
        # 寻找上涨段
        if i > 0 and hist_close[i] <= hist_close[i - 1]:
            i += 1
            continue

        rise_start = i
        rise_end = i
        for j in range(i + 1, len(hist_close)):
            if hist_close[j] > hist_close[j - 1] * 0.995:
                rise_end = j
            else:
                break

        rise_days = rise_end - rise_start
        if rise_days < 3:
            i = rise_end + 1
            continue

        rise_return = (hist_close[rise_end] / hist_close[rise_start]) - 1
        if rise_return < CONFIG["band_min_rise"]:
            i = rise_end + 1
            continue

        # 寻找回调段
        pullback_start = rise_end
        pullback_end = rise_end
        for j in range(rise_end + 1, min(rise_end + 15, len(hist_close))):
            if hist_close[j] < hist_close[j - 1] * 1.005:
                pullback_end = j
            else:
                break

        pullback_days = pullback_end - pullback_start
        if pullback_days < 1:
            i = pullback_end + 1
            continue

        # 检查回调是否缩量
        rise_avg_vol = np.mean(hist_vol[rise_start:rise_end + 1])
        pullback_avg_vol = np.mean(hist_vol[pullback_start:pullback_end + 1])
        is_shrinking = pullback_avg_vol < rise_avg_vol * CONFIG["vol_shrink_ratio"]

        # 检查最大回撤
        max_price = np.max(hist_close[rise_start:pullback_end + 1])
        min_after_peak = np.min(hist_close[rise_end:pullback_end + 1])
        max_drawdown = (max_price - min_after_peak) / max_price

        if max_drawdown <= CONFIG["band_max_drawdown"] and is_shrinking:
            bands.append({
                "rise_return": round(float(rise_return), 4),
                "pullback_return": round(float((hist_close[pullback_end] / hist_close[rise_end]) - 1), 4),
                "max_drawdown": round(float(max_drawdown), 4),
                "is_shrinking": is_shrinking,
            })

        i = pullback_end + 1

    has_band = len(bands) > 0
    best_band = bands[-1] if bands else {}
    return has_band, best_band


def screen_single_stock(close, high, low, volumes, amounts) -> tuple:
    """
    对单只股票进行波段适应性筛选
    返回: (passed, score, detail)
    """
    n = len(close)
    if n < 60:
        return False, 0, {"reason": "数据不足60天"}

    # 1. 流动性过滤
    avg_amount = np.mean(amounts[-20:])
    avg_volume = np.mean(volumes[-20:])

    if avg_amount < CONFIG["min_avg_amount"]:
        return False, 0, {"reason": f"日均成交额{avg_amount / 1e8:.2f}亿不足"}
    if avg_volume < CONFIG["min_avg_volume"]:
        return False, 0, {"reason": f"日均成交量不足"}

    # 2. 趋势过滤 - 计算均线
    ma5 = compute_sma(close, 5)
    ma10 = compute_sma(close, 10)
    ma20 = compute_sma(close, 20)
    ma60 = compute_sma(close, 60)

    c_close = close[-1]
    c_ma5, c_ma10, c_ma20, c_ma60 = ma5[-1], ma10[-1], ma20[-1], ma60[-1]

    if any(np.isnan([c_ma5, c_ma10, c_ma20, c_ma60])):
        return False, 0, {"reason": "均线计算存在NaN"}

    # 20日线必须向上
    ma20_angle = compute_ma_angle(ma20, 10)
    if CONFIG["require_ma20_up"] and (ma20_angle is None or ma20_angle <= 0):
        return False, 0, {"reason": f"20日线角度{ma20_angle:.1f}度，未向上"}

    # 多头排列
    if CONFIG["require_bullish_alignment"] and not (c_ma5 > c_ma10 > c_ma20):
        return False, 0, {"reason": "非多头排列"}

    if c_close < c_ma20:
        return False, 0, {"reason": "股价跌破20日线"}

    # 3. 波动率过滤
    high_20d = np.max(high[-20:])
    low_20d = np.min(low[-20:])
    amplitude_20d = (high_20d - low_20d) / low_20d

    if amplitude_20d < CONFIG["min_amplitude_20d"]:
        return False, 0, {"reason": f"20日振幅{amplitude_20d:.1%}不足"}
    if amplitude_20d > CONFIG["max_amplitude_20d"]:
        return False, 0, {"reason": f"20日振幅{amplitude_20d:.1%}过大"}

    daily_returns = np.diff(close[-20:]) / close[-20:-1]
    avg_daily_vol = np.std(daily_returns)

    if avg_daily_vol < CONFIG["min_daily_volatility"]:
        return False, 0, {"reason": f"日均波动{avg_daily_vol:.2%}不足"}
    if avg_daily_vol > CONFIG["max_daily_volatility"]:
        return False, 0, {"reason": f"日均波动{avg_daily_vol:.2%}过大"}

    # 4. 均线间距
    ma5_ma10_gap = (c_ma5 - c_ma10) / c_ma10
    ma10_ma20_gap = (c_ma10 - c_ma20) / c_ma20

    if ma5_ma10_gap > CONFIG["max_ma5_ma10_gap"]:
        return False, 0, {"reason": f"5-10日线间距{ma5_ma10_gap:.1%}过大"}
    if ma10_ma20_gap > CONFIG["max_ma10_ma20_gap"]:
        return False, 0, {"reason": f"10-20日线间距{ma10_ma20_gap:.1%}过大"}

    # 5. 量价配合
    vol_score = check_volume_pattern(close, volumes)

    # 6. 波段基因
    has_band, band_detail = check_recent_band_gene(close, volumes)

    # 7. 当前回踩5日线检查
    c_low = low[-1]
    is_touching_ma5 = c_low <= c_ma5 * CONFIG["pullback_tolerance"]
    is_closing_above = c_close > c_ma5
    vol_ma5 = np.mean(volumes[-5:])
    is_shrinking_vol = volumes[-1] < vol_ma5 * CONFIG["vol_shrink_ratio"] if vol_ma5 > 0 else False

    # 当前回踩信号
    pullback_signal = is_touching_ma5 and is_closing_above and is_shrinking_vol

    # ========== 综合评分 ==========
    score = 0.0

    # 趋势分 (0-30)
    if c_ma5 > c_ma10 > c_ma20 > c_ma60:
        score += 30
    elif c_ma5 > c_ma10 > c_ma20:
        score += 20
    else:
        score += 10

    # 波动分 (0-25)
    if 0.20 <= amplitude_20d <= 0.35:
        score += 25
    elif 0.15 <= amplitude_20d <= 0.40:
        score += 20
    else:
        score += 10

    # 量价分 (0-20)
    score += vol_score / 100 * 20

    # 波段基因分 (0-15)
    score += 15 if has_band else 5

    # 流动性分 (0-10)
    if avg_amount > 5e8:
        score += 10
    elif avg_amount > 2e8:
        score += 7
    else:
        score += 5

    detail = {
        "score": round(score, 1),
        "avg_amount_wan": round(avg_amount / 1e4, 0),
        "amplitude_20d": round(amplitude_20d, 4),
        "avg_volatility": round(avg_daily_vol, 4),
        "ma20_angle": round(ma20_angle, 1) if ma20_angle else None,
        "ma5_ma10_gap": round(ma5_ma10_gap, 4),
        "ma10_ma20_gap": round(ma10_ma20_gap, 4),
        "vol_score": round(vol_score, 1),
        "has_band_gene": has_band,
        "band_detail": band_detail,
        "pullback_signal": pullback_signal,
        "is_touching_ma5": is_touching_ma5,
        "is_closing_above": is_closing_above,
        "is_shrinking_vol": is_shrinking_vol,
        "close": round(float(c_close), 2),
        "ma5": round(float(c_ma5), 2),
    }

    return True, round(score, 1), detail


def detect_pullback_signal(close, high, low, volumes, idx) -> bool:
    """
    检测 idx 日是否出现"缩量回踩5日线"信号
    条件:
      1. 当日最低价触及5日线（容差2%）
      2. 收盘价在5日线上方
      3. 成交量缩至5日均量70%以下
      4. 多头排列 5>10>20
      5. 5日线向上
    """
    if idx < 20:
        return False

    ma5 = compute_sma(close[:idx + 1], 5)
    ma10 = compute_sma(close[:idx + 1], 10)
    ma20 = compute_sma(close[:idx + 1], 20)

    c_ma5 = ma5[idx]
    c_ma10 = ma10[idx]
    c_ma20 = ma20[idx]
    prev_ma5 = ma5[idx - 1]

    if any(np.isnan([c_ma5, c_ma10, c_ma20, prev_ma5])):
        return False

    # 多头排列
    if not (c_ma5 > c_ma10 > c_ma20):
        return False

    # 5日线向上
    if c_ma5 <= prev_ma5:
        return False

    # 缩量回踩5日线
    c_low = low[idx]
    c_close = close[idx]
    is_touching = c_low <= c_ma5 * CONFIG["pullback_tolerance"]
    is_above = c_close > c_ma5
    vol_ma5 = np.mean(volumes[max(0, idx - 4):idx + 1])
    is_shrinking = volumes[idx] < vol_ma5 * CONFIG["vol_shrink_ratio"] if vol_ma5 > 0 else False

    return is_touching and is_above and is_shrinking


# ==================== 数据获取 ====================

def init_cache_db():
    """初始化缓存数据库"""
    conn = sqlite3.connect(CACHE_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS stock_hist (
            code TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume REAL,
            amount REAL,
            PRIMARY KEY (code, date)
        )
    """)
    conn.commit()
    return conn


def get_stock_pool() -> list:
    """获取沪深300 + 中证500成分股"""
    import akshare as ak
    pool = {}
    try:
        hs300 = ak.index_stock_cons(symbol="000300")
        for _, row in hs300.iterrows():
            code = str(row["品种代码"]).strip().zfill(6)
            name = str(row["品种名称"]).strip()
            pool[code] = name
        print(f"[股票池] 沪深300: {len(hs300)} 只")
    except Exception as e:
        print(f"[警告] 获取沪深300成分股失败: {e}")

    try:
        zz500 = ak.index_stock_cons(symbol="000905")
        new_count = 0
        for _, row in zz500.iterrows():
            code = str(row["品种代码"]).strip().zfill(6)
            name = str(row["品种名称"]).strip()
            if code not in pool:
                pool[code] = name
                new_count += 1
        print(f"[股票池] 中证500: {len(zz500)} 只, 新增: {new_count}")
    except Exception as e:
        print(f"[警告] 获取中证500成分股失败: {e}")

    print(f"[股票池] 合计去重: {len(pool)} 只")
    return pool


def download_stock_data(code: str, start: str, end: str, conn, force: bool = False) -> tuple:
    """
    下载单只股票历史数据，优先从缓存读取
    返回: (DataFrame, from_cache: bool)
    DataFrame 列: date, open, high, low, close, volume, amount
    """
    import akshare as ak

    # 检查缓存
    if not force:
        cached = pd.read_sql(
            "SELECT date, open, high, low, close, volume, amount FROM stock_hist WHERE code=? ORDER BY date",
            conn, params=(code,)
        )
        if len(cached) >= 60:
            # 检查是否需要更新：缓存最新日期在 end 的5天内即视为足够
            # (考虑周末/节假日，实际最新交易日可能比 end 早几天)
            latest = cached["date"].max()
            latest_dt = datetime.strptime(str(latest), "%Y%m%d")
            end_dt = datetime.strptime(end, "%Y%m%d")
            if (end_dt - latest_dt).days <= 5:
                # 按日期范围过滤
                mask = (cached["date"] >= start) & (cached["date"] <= end)
                return cached[mask].reset_index(drop=True), True

    # 下载
    symbol = code_to_sina_symbol(code)
    max_retries = 3
    for attempt in range(max_retries):
        try:
            df = ak.stock_zh_a_daily(symbol=symbol, start_date=start, end_date=end, adjust="qfq")
            if df is None or len(df) == 0:
                return pd.DataFrame(), False

            # 标准化列名
            df = df.rename(columns={
                "date": "date", "open": "open", "high": "high",
                "low": "low", "close": "close", "volume": "volume", "amount": "amount"
            })
            df = df[["date", "open", "high", "low", "close", "volume", "amount"]].copy()
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d")

            # 写入缓存（批量写入更高效）
            rows = [(code, row["date"], row["open"], row["high"], row["low"],
                     row["close"], row["volume"], row["amount"]) for _, row in df.iterrows()]
            conn.executemany(
                "INSERT OR REPLACE INTO stock_hist (code, date, open, high, low, close, volume, amount) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows
            )
            conn.commit()
            return df, False

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1 * (attempt + 1))
            else:
                print(f"[下载失败] {code}: {e}")
                return pd.DataFrame(), False


def batch_download(stock_pool: dict, start: str, end: str, conn, max_stocks: int = 0) -> dict:
    """批量下载股票数据，返回 {code: DataFrame}"""
    data = {}
    codes = list(stock_pool.keys())
    if max_stocks > 0:
        codes = codes[:max_stocks]

    total = len(codes)
    fail_count = 0
    cache_count = 0
    dl_count = 0

    for i, code in enumerate(codes):
        if i > 0 and i % 50 == 0:
            print(f"[下载进度] {i}/{total}, 缓存:{cache_count}, 下载:{dl_count}, 失败:{fail_count}")

        try:
            df, from_cache = download_stock_data(code, start, end, conn)
            if from_cache:
                cache_count += 1
            else:
                dl_count += 1

            if len(df) >= 60:
                data[code] = df
            else:
                fail_count += 1
        except Exception:
            fail_count += 1

        # 限流: 仅对实际网络下载的请求做延迟
        if not from_cache and i > 0 and i % 5 == 0:
            time.sleep(0.3)

    print(f"[下载完成] 缓存:{cache_count}, 下载:{dl_count}, 失败:{fail_count}, 可用:{len(data)}")
    return data


# ==================== 回测逻辑 ====================

def run_backtest(stock_data: dict, stock_pool: dict, start_date: str, end_date: str) -> dict:
    """
    回测：逐日扫描所有股票，找出"缩量回踩5日线"信号，
    跟踪后续3-5日是否涨10%
    只统计 start_date ~ end_date 范围内的信号
    """
    print(f"[回测] 开始回测 ({start_date} ~ {end_date})...")
    signals = []  # 所有信号记录
    start_dt = start_date  # 格式 YYYYMMDD, 字符串比较即可
    end_dt = end_date

    for code, df in stock_data.items():
        if len(df) < 80:
            continue

        close_arr = df["close"].values.astype(float)
        high_arr = df["high"].values.astype(float)
        low_arr = df["low"].values.astype(float)
        vol_arr = df["volume"].values.astype(float)
        amt_arr = df["amount"].values.astype(float)
        dates = df["date"].values

        # 从第60个交易日开始扫描，截止到还有足够后续数据的位置
        for idx in range(60, len(close_arr) - CONFIG["target_days_max"]):
            signal_date = str(dates[idx])

            # 只统计回测日期范围内的信号
            if signal_date < start_dt or signal_date > end_dt:
                continue

            # 先检查基础筛选条件
            # 1. 流动性
            avg_amt = np.mean(amt_arr[max(0, idx - 19):idx + 1])
            if avg_amt < CONFIG["min_avg_amount"]:
                continue

            # 2. 检测回踩信号
            if not detect_pullback_signal(close_arr, high_arr, low_arr, vol_arr, idx):
                continue

            # 3. 追踪后续涨幅
            entry_price = close_arr[idx]
            best_rise = 0.0
            target_hit = False
            hit_day = -1

            for d in range(CONFIG["target_days_min"], CONFIG["target_days_max"] + 1):
                if idx + d >= len(close_arr):
                    break
                future_rise = (close_arr[idx + d] - entry_price) / entry_price
                best_rise = max(best_rise, future_rise)
                if future_rise >= CONFIG["target_rise"]:
                    target_hit = True
                    hit_day = d
                    break

            # 如果未在3-5日达标，继续计算5日内最大涨幅
            if not target_hit:
                for d in range(1, CONFIG["target_days_max"] + 1):
                    if idx + d >= len(close_arr):
                        break
                    future_rise = (close_arr[idx + d] - entry_price) / entry_price
                    best_rise = max(best_rise, future_rise)

            # 计算最大回撤
            max_drawdown = 0.0
            for d in range(1, CONFIG["target_days_max"] + 1):
                if idx + d >= len(close_arr):
                    break
                lowest = np.min(low_arr[idx + 1:idx + d + 1])
                dd = (entry_price - lowest) / entry_price
                max_drawdown = max(max_drawdown, dd)

            signals.append({
                "code": code,
                "name": stock_pool.get(code, ""),
                "signal_date": signal_date,
                "entry_price": round(float(entry_price), 2),
                "target_hit": target_hit,
                "hit_day": hit_day,
                "best_rise_5d": round(float(best_rise), 4),
                "max_drawdown_5d": round(float(max_drawdown), 4),
            })

    # 统计汇总
    total_signals = len(signals)
    hits = [s for s in signals if s["target_hit"]]
    misses = [s for s in signals if not s["target_hit"]]

    summary = {
        "total_signals": total_signals,
        "hit_count": len(hits),
        "miss_count": len(misses),
        "success_rate": round(len(hits) / total_signals, 4) if total_signals > 0 else 0,
        "avg_rise_5d": round(np.mean([s["best_rise_5d"] for s in signals]), 4) if signals else 0,
        "avg_rise_hit": round(np.mean([s["best_rise_5d"] for s in hits]), 4) if hits else 0,
        "avg_rise_miss": round(np.mean([s["best_rise_5d"] for s in misses]), 4) if misses else 0,
        "avg_drawdown": round(np.mean([s["max_drawdown_5d"] for s in signals]), 4) if signals else 0,
        "avg_hit_day": round(np.mean([s["hit_day"] for s in hits]), 1) if hits else 0,
    }

    print(f"[回测结果] 信号数: {total_signals}, 成功: {len(hits)}, "
          f"成功率: {summary['success_rate']:.1%}, 平均涨幅: {summary['avg_rise_5d']:.1%}")

    # 按月统计
    monthly = {}
    for s in signals:
        month = s["signal_date"][:6]
        if month not in monthly:
            monthly[month] = {"total": 0, "hit": 0}
        monthly[month]["total"] += 1
        if s["target_hit"]:
            monthly[month]["hit"] += 1

    summary["monthly"] = monthly

    return {"summary": summary, "signals": signals}


# ==================== 实时筛选逻辑 ====================

def run_screen(stock_data: dict, stock_pool: dict) -> list:
    """实时筛选当前符合"缩量回踩5日线"形态的个股"""
    print("[筛选] 开始扫描...")
    results = []

    for code, df in stock_data.items():
        if len(df) < 60:
            continue

        close_arr = df["close"].values.astype(float)
        high_arr = df["high"].values.astype(float)
        low_arr = df["low"].values.astype(float)
        vol_arr = df["volume"].values.astype(float)
        amt_arr = df["amount"].values.astype(float)

        # 先做基础筛选
        passed, score, detail = screen_single_stock(close_arr, high_arr, low_arr, vol_arr, amt_arr)
        if not passed:
            continue

        # 额外加分: 当前正在回踩5日线
        if detail.get("pullback_signal"):
            score = round(score + 10, 1)  # 回踩信号额外加分
            detail["score"] = score

        if score >= CONFIG["min_score"]:
            results.append({
                "code": code,
                "name": stock_pool.get(code, ""),
                "score": score,
                "detail": detail,
            })

    # 按评分排序
    results.sort(key=lambda x: x["score"], reverse=True)

    print(f"[筛选结果] 符合条件: {len(results)} 只")
    for i, r in enumerate(results[:20]):
        d = r["detail"]
        print(f"  [{i + 1}] {r['code']} {r['name']} 评分:{r['score']} "
              f"振幅:{d.get('amplitude_20d', 0):.1%} "
              f"回踩:{d.get('pullback_signal', False)} "
              f"波段基因:{d.get('has_band_gene', False)}")

    return results


# ==================== 结果输出 ====================

def save_backtest_result(result: dict, end_date: str):
    """保存回测结果"""
    # 汇总 CSV
    summary = result["summary"]
    summary_rows = [{
        "指标": k,
        "值": str(v) if k != "monthly" else ""
    } for k, v in summary.items() if k != "monthly"]

    # 月度统计
    for month, data in summary.get("monthly", {}).items():
        rate = data["hit"] / data["total"] if data["total"] > 0 else 0
        summary_rows.append({"指标": f"月度_{month}", "值": f"信号{data['total']},成功{data['hit']},率{rate:.1%}"})

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(OUTPUT_DIR, f"backtest_summary_{end_date}.csv"),
        index=False, encoding="utf-8-sig"
    )

    # 信号明细 CSV
    signals_df = pd.DataFrame(result["signals"])
    if len(signals_df) > 0:
        signals_df.to_csv(
            os.path.join(OUTPUT_DIR, f"backtest_signals_{end_date}.csv"),
            index=False, encoding="utf-8-sig"
        )

    # JSON 完整结果
    with open(os.path.join(OUTPUT_DIR, f"backtest_result_{end_date}.json"), "w", encoding="utf-8") as f:
        # 移除 monthly 中的非序列化内容已在 summary 中
        save_data = {k: v for k, v in result.items()}
        json.dump(save_data, f, ensure_ascii=False, indent=2, default=str)


def save_screen_result(results: list, end_date: str):
    """保存筛选结果"""
    rows = []
    for r in results:
        d = r["detail"]
        rows.append({
            "股票代码": r["code"],
            "股票名称": r["name"],
            "评分": r["score"],
            "收盘价": d.get("close", ""),
            "MA5": d.get("ma5", ""),
            "20日振幅": f"{d.get('amplitude_20d', 0):.1%}",
            "日均波动": f"{d.get('avg_volatility', 0):.2%}",
            "20日角度": f"{d.get('ma20_angle', '')}°",
            "5-10日线间距": f"{d.get('ma5_ma10_gap', 0):.1%}",
            "量价评分": d.get("vol_score", ""),
            "波段基因": "有" if d.get("has_band_gene") else "无",
            "当前回踩信号": "是" if d.get("pullback_signal") else "否",
            "触及MA5": "是" if d.get("is_touching_ma5") else "否",
            "缩量": "是" if d.get("is_shrinking_vol") else "否",
            "收盘在MA5上": "是" if d.get("is_closing_above") else "否",
            "日均成交额(万)": d.get("avg_amount_wan", ""),
        })

    df = pd.DataFrame(rows)
    df.to_csv(
        os.path.join(OUTPUT_DIR, f"screen_result_{end_date}.csv"),
        index=False, encoding="utf-8-sig"
    )

    with open(os.path.join(OUTPUT_DIR, f"screen_result_{end_date}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)


# ==================== 主流程 ====================

async def main():
    sdk = CodeActSDK()

    try:
        import akshare as ak
    except ImportError:
        await sdk.submit_result(
            result_mode=RESULT_MODE, status="error",
            message="akshare 未安装，请先 pip install akshare"
        )
        return

    # 初始化缓存
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    conn = init_cache_db()

    # 获取股票池
    stock_pool = get_stock_pool()
    if not stock_pool:
        await sdk.submit_result(
            result_mode=RESULT_MODE, status="error",
            message="获取股票池失败"
        )
        return

    # 计算下载数据的起始日期（多取一些天数保证指标计算）
    if MODE == "backtest":
        # 回测需要从 start_date 开始，多取60天用于计算指标
        dt_start = datetime.strptime(START_DATE, "%Y%m%d") - timedelta(days=120)
        dl_start = dt_start.strftime("%Y%m%d")
        dl_end = END_DATE
    else:
        # 筛选只需要最近约120个交易日
        dt_start = datetime.strptime(END_DATE, "%Y%m%d") - timedelta(days=200)
        dl_start = dt_start.strftime("%Y%m%d")
        dl_end = END_DATE

    print(f"[数据范围] 下载: {dl_start} ~ {dl_end}")

    # 批量下载数据
    stock_data = batch_download(stock_pool, dl_start, dl_end, conn)
    conn.close()

    if not stock_data:
        await sdk.submit_result(
            result_mode=RESULT_MODE, status="error",
            message="未能下载到任何股票数据，可能是网络问题"
        )
        return

    # 执行模式
    if MODE == "backtest":
        result = run_backtest(stock_data, stock_pool, START_DATE, END_DATE)
        save_backtest_result(result, END_DATE)

        summary = result["summary"]
        monthly_lines = []
        for month, data in sorted(summary.get("monthly", {}).items()):
            rate = data["hit"] / data["total"] if data["total"] > 0 else 0
            monthly_lines.append(f"  {month}: 信号{data['total']}次, 成功{data['hit']}次, 率{rate:.1%}")

        message = (
            f"波段回测完成 ({START_DATE} ~ {END_DATE})\n"
            f"信号总数: {summary['total_signals']}\n"
            f"达标次数: {summary['hit_count']} (3-5日涨10%)\n"
            f"成功率: {summary['success_rate']:.1%}\n"
            f"5日平均涨幅: {summary['avg_rise_5d']:.1%}\n"
            f"达标平均涨幅: {summary['avg_rise_hit']:.1%}\n"
            f"未达标平均涨幅: {summary['avg_rise_miss']:.1%}\n"
            f"5日平均最大回撤: {summary['avg_drawdown']:.1%}\n"
            f"达标平均天数: {summary['avg_hit_day']:.1f}\n"
            f"\n月度统计:\n" + "\n".join(monthly_lines)
        )

    else:  # screen
        results = run_screen(stock_data, stock_pool)
        save_screen_result(results, END_DATE)

        # 分离有回踩信号和无回踩信号的
        with_signal = [r for r in results if r["detail"].get("pullback_signal")]
        without_signal = [r for r in results if not r["detail"].get("pullback_signal")]

        lines_top = []
        for i, r in enumerate(with_signal[:15]):
            d = r["detail"]
            lines_top.append(
                f"  {i + 1}. {r['code']} {r['name']} 评分:{r['score']} "
                f"振幅:{d.get('amplitude_20d', 0):.1%} "
                f"波段基因:{'有' if d.get('has_band_gene') else '无'}"
            )

        message = (
            f"波段筛选完成 ({END_DATE})\n"
            f"符合条件的个股: {len(results)} 只\n"
            f"其中当前出现回踩信号: {len(with_signal)} 只\n\n"
        )
        if with_signal:
            message += "【当前回踩信号个股】\n" + "\n".join(lines_top) + "\n\n"
        if without_signal:
            message += f"【潜力个股（符合筛选但暂无回踩信号）】{len(without_signal)} 只\n"

        message += f"\n详细结果已保存至: screen_result_{END_DATE}.csv"

    print(f"\n[结果] {message}")

    await sdk.submit_result(
        result_mode=RESULT_MODE,
        status="success",
        message=message,
        data={"mode": MODE, "end_date": END_DATE},
    )


if __name__ == "__main__":
    asyncio.run(main())

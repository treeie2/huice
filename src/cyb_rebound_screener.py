#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创业板反弹筛选器 - 站稳250/30/5日线，反弹空间10%-15%

核心逻辑:
  1. 筛选创业板（300/301开头）个股
  2. 当前收盘价站稳MA5、MA30、MA250三条均线（收盘价 > 各均线）
  3. 存在10%-15%的反弹空间（从近期高点回落，且上方有技术压力位）
  4. 综合评分排序
"""

import asyncio
import sys
import os
import json
import time
import sqlite3
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# ==================== 参数区 ====================
RESULT_MODE = sys.argv[1] if len(sys.argv) > 1 else "display_only"
START_DATE = sys.argv[2] if len(sys.argv) > 2 else "20240101"
END_DATE = sys.argv[3] if len(sys.argv) > 3 else datetime.now().strftime("%Y%m%d")

OUTPUT_DIR = "./codeact/output"
CACHE_DB = os.path.join(OUTPUT_DIR, "cyb_rebound_cache.db")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================== 筛选配置 ====================
CONFIG = {
    # 流动性要求
    "min_avg_amount": 5e7,           # 近20日日均成交额 >= 5000万（创业板放宽）
    "min_avg_volume": 300000,        # 近20日日均成交量 >= 30万股

    # 均线站稳条件
    "above_ma5_pct": 0.00,           # 收盘价在MA5上方（正值=站稳上方，负值=允许略低）
    "above_ma30_pct": 0.00,          # 收盘价在MA30上方
    "above_ma250_pct": 0.00,         # 收盘价在MA250上方

    # MA250需要向上（趋势保护）
    "require_ma250_up": True,        # 250日线必须拐头向上

    # 反弹空间
    "min_rebound_pct": 0.10,         # 最小反弹空间 10%
    "max_rebound_pct": 0.15,         # 最大反弹空间 15%

    # 近期回调幅度（创造反弹条件）
    "min_pullback_pct": 0.08,        # 从20日高点至少回落8%
    "max_pullback_pct": 0.30,        # 最大回落30%（避免破位）

    # 评分阈值
    "min_score": 55,
}


def code_to_sina_symbol(code: str) -> str:
    """纯数字股票代码转 Sina 格式"""
    code = str(code).strip().zfill(6)
    if code.startswith(("6", "9")):
        return f"sh{code}"
    else:
        return f"sz{code}"


def compute_sma(series: np.ndarray, period: int) -> np.ndarray:
    """计算简单移动平均线"""
    if len(series) < period:
        return np.full(len(series), np.nan)
    result = np.full(len(series), np.nan)
    cumsum = np.cumsum(series)
    cumsum = np.insert(cumsum, 0, 0)
    result[period - 1:] = (cumsum[period:] - cumsum[:-period]) / period
    return result


def compute_ma_angle(ma_values: np.ndarray, period: int = 10) -> float:
    """计算均线上涨角度（度）"""
    tail = ma_values[-period:]
    valid_mask = ~np.isnan(tail)
    if np.sum(valid_mask) < period // 2:
        return None
    tail = tail[valid_mask]
    if len(tail) < 3:
        return None
    x = np.arange(len(tail), dtype=float)
    y = tail.astype(float)
    slope = np.polyfit(x, y, 1)[0]
    if y.mean() == 0:
        return None
    angle = np.degrees(np.arctan(slope / y.mean() * 100))
    return angle


def screen_single_stock(close: np.ndarray, high: np.ndarray, low: np.ndarray,
                        volumes: np.ndarray, amounts: np.ndarray) -> tuple:
    """对单只创业板股票进行反弹条件筛选"""
    n = len(close)
    if n < 260:
        return False, 0, {"reason": "数据不足260天（需要250日均线）"}

    # ---- 1. 流动性过滤 ----
    avg_amount = np.mean(amounts[-20:])
    avg_volume = np.mean(volumes[-20:])
    if avg_amount < CONFIG["min_avg_amount"]:
        return False, 0, {"reason": f"日均成交额{avg_amount/1e4:.0f}万不足5000万"}
    if avg_volume < CONFIG["min_avg_volume"]:
        return False, 0, {"reason": "日均成交量不足"}

    # ---- 2. 计算均线 ----
    ma5 = compute_sma(close, 5)
    ma10 = compute_sma(close, 10)
    ma30 = compute_sma(close, 30)
    ma60 = compute_sma(close, 60)
    ma120 = compute_sma(close, 120)
    ma250 = compute_sma(close, 250)

    c_close = close[-1]
    c_ma5 = ma5[-1]
    c_ma10 = ma10[-1]
    c_ma30 = ma30[-1]
    c_ma60 = ma60[-1]
    c_ma120 = ma120[-1]
    c_ma250 = ma250[-1]

    if any(np.isnan([c_ma5, c_ma10, c_ma30, c_ma60, c_ma120, c_ma250])):
        return False, 0, {"reason": "均线存在NaN值"}

    # ---- 3. 站稳三条均线 ----
    above_ma5 = c_close > c_ma5 * (1 + CONFIG["above_ma5_pct"])
    above_ma30 = c_close > c_ma30 * (1 + CONFIG["above_ma30_pct"])
    above_ma250 = c_close > c_ma250 * (1 + CONFIG["above_ma250_pct"])

    if not (above_ma5 and above_ma30 and above_ma250):
        missing = []
        if not above_ma5: missing.append("MA5")
        if not above_ma30: missing.append("MA30")
        if not above_ma250: missing.append("MA250")
        return False, 0, {"reason": f"未站稳: {', '.join(missing)}"}

    # ---- 4. 250日线必须向上 ----
    ma250_angle = None
    if CONFIG["require_ma250_up"]:
        ma250_angle = compute_ma_angle(ma250, 20)
        if ma250_angle is None or ma250_angle <= 0:
            angle_str = f"{ma250_angle:.1f}" if ma250_angle else "N/A"
            return False, 0, {"reason": f"250日线角度{angle_str}度，未向上"}

    # ---- 5. 计算反弹空间 ----
    # 近期高点（20日/60日高点）
    high_20d = np.max(high[-20:])
    high_60d = np.max(high[-60:])

    # 当前收盘价距20日高点的距离
    pullback_from_20d = (high_20d - c_close) / high_20d

    # 反弹空间判断：
    # 场景A：近期有回调，距20日高点10%-15%
    # 场景B：横盘突破，距60日高点10%-15%
    rebound_pct_from_20d = (high_20d - c_close) / c_close
    rebound_pct_from_60d = (high_60d - c_close) / c_close

    # 主要看20日高点的反弹空间
    rebound_pct = rebound_pct_from_20d
    rebound_target = high_20d

    # 如果20日空间不够，看60日
    if rebound_pct < CONFIG["min_rebound_pct"]:
        rebound_pct = rebound_pct_from_60d
        rebound_target = high_60d

    has_rebound_space = CONFIG["min_rebound_pct"] <= rebound_pct <= CONFIG["max_rebound_pct"]

    # 同时检查：从高点回落了多少（确认是"反弹"而不是"创新高"）
    has_pullback = CONFIG["min_pullback_pct"] <= pullback_from_20d <= CONFIG["max_pullback_pct"]

    # ---- 6. 量价分析 ----
    # 最近5日成交量 vs 20日均量
    vol_5 = np.mean(volumes[-5:])
    vol_20 = np.mean(volumes[-20:])
    vol_ratio = vol_5 / vol_20 if vol_20 > 0 else 1.0

    # 最近是否缩量企稳（缩量 + 小阳线更健康）
    recent_returns = np.diff(close[-10:]) / close[-10:-1]
    avg_recent_return = np.mean(recent_returns[-5:])
    vol_shrinking = vol_ratio < 0.85

    # ---- 7. 均线排列 ----
    # 多头排列程度
    is_bullish_5_30 = c_ma5 > c_ma30
    is_bullish_30_250 = c_ma30 > c_ma250
    is_bullish_full = c_ma5 > c_ma10 > c_ma30 > c_ma60 > c_ma120 > c_ma250

    # ---- 综合评分 (0-100) ----
    score = 0.0

    # 均线站稳程度 (0-25)
    # 距MA5越近越好（刚回踩确认）
    dist_to_ma5 = (c_close - c_ma5) / c_ma5
    if 0 <= dist_to_ma5 <= 0.03:
        score += 25
    elif 0.03 < dist_to_ma5 <= 0.06:
        score += 18
    else:
        score += 10

    # 250日线上方空间 (0-15)
    dist_to_ma250 = (c_close - c_ma250) / c_ma250
    if 0 < dist_to_ma250 <= 0.15:
        score += 15  # 刚突破250日线，空间更大
    elif 0.15 < dist_to_ma250 <= 0.30:
        score += 12
    elif dist_to_ma250 > 0.30:
        score += 8   # 离250太远，回调风险
    else:
        score += 3

    # 反弹空间分 (0-20)
    if 0.10 <= rebound_pct <= 0.15:
        score += 20  # 恰好10%-15%的最佳空间
    elif 0.08 <= rebound_pct < 0.10:
        score += 12
    elif rebound_pct > 0.15:
        score += 5   # 空间太大说明跌太多

    # 多头排列分 (0-15)
    if is_bullish_full:
        score += 15
    elif is_bullish_5_30 and is_bullish_30_250:
        score += 12
    elif is_bullish_30_250:
        score += 8
    else:
        score += 3   # 虽站稳但排列不完美

    # 量价健康分 (0-15)
    if vol_shrinking and avg_recent_return > -0.01:
        score += 15  # 缩量企稳
    elif vol_shrinking:
        score += 10  # 缩量但偏弱
    elif vol_ratio < 1.1:
        score += 8
    else:
        score += 4

    # 趋势向上分 (0-10)
    ma30_angle = compute_ma_angle(ma30, 10)
    if ma30_angle and ma30_angle > 5:
        score += 10
    elif ma30_angle and ma30_angle > 0:
        score += 6
    else:
        score += 2

    detail = {
        "score": round(score, 1),
        "close": round(float(c_close), 2),
        "ma5": round(float(c_ma5), 2),
        "ma30": round(float(c_ma30), 2),
        "ma250": round(float(c_ma250), 2),
        "dist_to_ma5_pct": round(float(dist_to_ma5) * 100, 2),
        "dist_to_ma250_pct": round(float(dist_to_ma250) * 100, 2),
        "high_20d": round(float(high_20d), 2),
        "high_60d": round(float(high_60d), 2),
        "pullback_from_20d_pct": round(float(pullback_from_20d) * 100, 2),
        "rebound_pct": round(float(rebound_pct) * 100, 2),
        "rebound_target": round(float(rebound_target), 2),
        "vol_ratio": round(float(vol_ratio), 2),
        "vol_shrinking": vol_shrinking,
        "ma250_angle": round(float(ma250_angle), 1) if ma250_angle is not None else None,
        "ma30_angle": round(float(ma30_angle), 1) if ma30_angle else None,
        "is_bullish_full": is_bullish_full,
        "above_ma5": above_ma5,
        "above_ma30": above_ma30,
        "above_ma250": above_ma250,
        "avg_amount_wan": round(avg_amount / 1e4, 0),
        "avg_volume_wan": round(avg_volume / 1e4, 0),
    }

    return True, round(score, 1), detail


# ==================== 数据获取 ====================

def get_chinext_pool() -> dict:
    """获取创业板股票池（代码300/301开头）"""
    import akshare as ak
    pool = {}
    try:
        # 获取全A股列表
        stock_info = ak.stock_info_a_code_name()
        for _, row in stock_info.iterrows():
            code = str(row["code"]).strip().zfill(6)
            name = str(row["name"]).strip()
            if code.startswith(("300", "301")):
                pool[code] = name
        print(f"[创业板股票池] {len(pool)} 只 (300/301开头)")
    except Exception as e:
        print(f"[警告] 获取股票列表失败: {e}")
        # 备选：直接拉创业板实时行情
        try:
            cy_df = ak.stock_cy_a_spot_em()
            for _, row in cy_df.iterrows():
                code = str(row["代码"]).strip().zfill(6)
                name = str(row["名称"]).strip()
                pool[code] = name
            print(f"[创业板股票池-备用] {len(pool)} 只")
        except Exception as e2:
            print(f"[错误] 备选方案也失败: {e2}")
    return pool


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


def download_stock_data(code: str, start: str, end: str, conn) -> pd.DataFrame:
    """下载单只股票数据，优先缓存"""
    import akshare as ak

    # 检查缓存
    cached = pd.read_sql(
        "SELECT date, open, high, low, close, volume, amount FROM stock_hist WHERE code=? ORDER BY date",
        conn, params=(code,)
    )
    if len(cached) >= 250:
        latest = cached["date"].max()
        latest_dt = datetime.strptime(str(latest), "%Y%m%d")
        end_dt = datetime.strptime(end, "%Y%m%d")
        if (end_dt - latest_dt).days <= 5:
            mask = (cached["date"] >= start) & (cached["date"] <= end)
            return cached[mask].reset_index(drop=True)

    # 网络下载
    symbol = code_to_sina_symbol(code)
    for attempt in range(3):
        try:
            df = ak.stock_zh_a_daily(symbol=symbol, start_date=start, end_date=end, adjust="qfq")
            if df is None or len(df) == 0:
                return pd.DataFrame()

            df = df.rename(columns={
                "date": "date", "open": "open", "high": "high",
                "low": "low", "close": "close", "volume": "volume", "amount": "amount"
            })
            df = df[["date", "open", "high", "low", "close", "volume", "amount"]].copy()
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y%m%d")

            rows = [(code, row["date"], row["open"], row["high"], row["low"],
                     row["close"], row["volume"], row["amount"]) for _, row in df.iterrows()]
            conn.executemany(
                "INSERT OR REPLACE INTO stock_hist (code, date, open, high, low, close, volume, amount) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows
            )
            conn.commit()
            return df
        except Exception as e:
            if attempt < 2:
                time.sleep(1 * (attempt + 1))
            else:
                return pd.DataFrame()


def batch_download(stock_pool: dict, start: str, end: str, conn) -> dict:
    """批量下载数据"""
    data = {}
    codes = list(stock_pool.keys())
    total = len(codes)
    cache_hit = 0
    dl_count = 0
    fail_count = 0

    for i, code in enumerate(codes):
        if i > 0 and i % 50 == 0:
            print(f"  [{i}/{total}] 缓存:{cache_hit} 下载:{dl_count} 失败:{fail_count}")

        try:
            df = download_stock_data(code, start, end, conn)
            if len(df) >= 260:
                data[code] = df
                cache_hit += 1
            elif len(df) > 0:
                data[code] = df
                dl_count += 1
            else:
                fail_count += 1
        except Exception:
            fail_count += 1

        if i % 10 == 0:
            time.sleep(0.15)

    print(f"  [完成] 总计:{len(data)} 缓存:{cache_hit} 下载:{dl_count} 失败:{fail_count}")
    return data


# ==================== 筛选主逻辑 ====================

async def run_screen():
    """执行创业板反弹筛选"""
    import akshare as ak

    print("=" * 60)
    print("  创业板反弹筛选器 - 站稳250/30/5日线，反弹10%-15%")
    print("=" * 60)

    # 初始化
    conn = init_cache_db()

    # 获取创业板股票池
    print("\n[1/4] 获取创业板股票池...")
    stock_pool = get_chinext_pool()
    if not stock_pool:
        print("[错误] 未能获取创业板股票池")
        conn.close()
        return

    # 数据下载范围（至少需要260天算MA250，多取一些安全边界）
    dt_end = datetime.strptime(END_DATE, "%Y%m%d")
    dt_start = dt_end - timedelta(days=400)  # 取400天足够覆盖
    dl_start = dt_start.strftime("%Y%m%d")

    print(f"\n[2/4] 下载历史数据 ({dl_start} ~ {END_DATE})...")
    print(f"  股票总数: {len(stock_pool)} 只（创业板）")
    stock_data = batch_download(stock_pool, dl_start, END_DATE, conn)
    conn.close()

    if not stock_data:
        print("[错误] 未能下载到任何数据")
        return

    # 筛选
    print(f"\n[3/4] 开始筛选... (可分析股票: {len(stock_data)} 只)")
    results = []
    total = len(stock_data)

    for i, (code, df) in enumerate(stock_data.items()):
        if i > 0 and i % 100 == 0:
            print(f"  进度: {i}/{total}, 已筛选出: {len(results)} 只")

        if len(df) < 260:
            continue

        close_arr = df["close"].values.astype(float)
        high_arr = df["high"].values.astype(float)
        low_arr = df["low"].values.astype(float)
        vol_arr = df["volume"].values.astype(float)
        amt_arr = df["amount"].values.astype(float)

        passed, score, detail = screen_single_stock(
            close_arr, high_arr, low_arr, vol_arr, amt_arr
        )
        if passed and score >= CONFIG["min_score"]:
            results.append({
                "code": code,
                "name": stock_pool.get(code, ""),
                "score": score,
                "detail": detail,
            })

    # 排序
    results.sort(key=lambda x: x["score"], reverse=True)

    # 输出结果
    print(f"\n[4/4] 筛选结果 (最低评分: {CONFIG['min_score']})")
    print("=" * 80)

    if not results:
        print("  [!] 没有符合条件的个股")
        print("  可能原因：当前市场环境较弱，或筛选条件偏严格")
        return

    print(f"  符合条件的个股: {len(results)} 只\n")
    print(f"  {'排名':<4} {'代码':<8} {'名称':<10} {'评分':<6} {'现价':<8} {'MA5':<8} {'MA30':<8} {'MA250':<10} {'反弹空间':<10} {'20日回调':<10}")
    print(f"  {'-'*90}")

    for rank, r in enumerate(results, 1):
        d = r["detail"]
        print(f"  {rank:<4} {r['code']:<8} {r['name']:<10} {r['score']:<6} "
              f"{d['close']:<8.2f} {d['ma5']:<8.2f} {d['ma30']:<8.2f} {d['ma250']:<10.2f} "
              f"{d['rebound_pct']:<8.1f}%  {d['pullback_from_20d_pct']:<8.1f}%")

    print(f"\n  {'='*80}")
    print(f"  [*] 详细分析\n")

    for rank, r in enumerate(results[:15], 1):
        d = r["detail"]
        print(f"  [{rank}] {r['code']} {r['name']}  评分:{r['score']}")
        print(f"       现价: {d['close']}  |  MA5: {d['ma5']}  |  MA30: {d['ma30']}  |  MA250: {d['ma250']}")
        print(f"       距MA5: {d['dist_to_ma5_pct']}%  |  距MA250: {d['dist_to_ma250_pct']}%")
        print(f"       20日高点: {d['high_20d']} | 60日高点: {d['high_60d']}")
        print(f"       反弹空间: {d['rebound_pct']}% -> 目标价约 {d['rebound_target']}")
        print(f"       20日回调: {d['pullback_from_20d_pct']}%  |  量比(5/20日): {d['vol_ratio']}")
        print(f"       多头排列: {'[完美]' if d['is_bullish_full'] else '[部分]'}  |  缩量企稳: {'[是]' if d['vol_shrinking'] else '[否]'}")
        print(f"       MA30角度: {d['ma30_angle']}deg  |  MA250角度: {d['ma250_angle']}deg")
        print()

    # 保存结果
    save_results(results)

    print(f"\n  详细结果已保存至: {OUTPUT_DIR}/cyb_rebound_{END_DATE}.csv")


def save_results(results: list):
    """保存筛选结果到CSV和JSON"""
    rows = []
    for r in results:
        d = r["detail"]
        rows.append({
            "股票代码": r["code"],
            "股票名称": r["name"],
            "评分": r["score"],
            "现价": d["close"],
            "MA5": d["ma5"],
            "MA30": d["ma30"],
            "MA250": d["ma250"],
            "距MA5(%)": d["dist_to_ma5_pct"],
            "距MA250(%)": d["dist_to_ma250_pct"],
            "20日高点": d["high_20d"],
            "60日高点": d["high_60d"],
            "反弹空间(%)": d["rebound_pct"],
            "20日回调(%)": d["pullback_from_20d_pct"],
            "量比(5/20)": d["vol_ratio"],
            "缩量企稳": "是" if d["vol_shrinking"] else "否",
            "多头排列": "完美" if d["is_bullish_full"] else "部分",
            "MA30角度": d.get("ma30_angle", ""),
            "MA250角度": d.get("ma250_angle", ""),
            "日均成交(万)": d["avg_amount_wan"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(
        os.path.join(OUTPUT_DIR, f"cyb_rebound_{END_DATE}.csv"),
        index=False, encoding="utf-8-sig"
    )

    with open(os.path.join(OUTPUT_DIR, f"cyb_rebound_{END_DATE}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)

    print(f"  CSV: {OUTPUT_DIR}/cyb_rebound_{END_DATE}.csv")


if __name__ == "__main__":
    asyncio.run(run_screen())

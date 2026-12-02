"""步骤 1：下载并清洗 2024–2025 年跨洲四市场真实官方电价数据。

支持市场：
- AEMO_SA1  (澳大利亚南澳, AUD/MWh)
- AEMO_VIC1 (澳大利亚维多利亚, AUD/MWh)
- DE_LU     (德国/卢森堡, EUR/MWh)
- NL        (荷兰, EUR/MWh)

输出：
- data/processed/{market_lower}_hourly_2024_2025.csv (每市场严格 17,544 行)
- results/data_profile.json
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) TSFM-BESS-Benchmark/2.0"


def fetch_url(url: str, dest: Path, retries: int = 5, polite_delay: float = 0.0) -> Path:
    """下载文件到本地并支持断点续传（已有非空文件则跳过）。"""
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if polite_delay > 0.0:
                time.sleep(polite_delay)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} for {url}")
                data = resp.read()
            if len(data) < 50:
                raise RuntimeError(f"Empty payload ({len(data)} bytes) for {url}")
            dest.write_bytes(data)
            return dest
        except urllib.error.HTTPError as err:
            last_err = err
            wait_s = (3.5 * attempt) if err.code == 429 else (1.5 * attempt)
            print(f"  [重试 {attempt}/{retries}] {url}: {err} (等待 {wait_s:.1f}s)")
            time.sleep(wait_s)
        except Exception as err:
            last_err = err
            print(f"  [重试 {attempt}/{retries}] {url}: {err}")
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"下载失败 {url}: {last_err}")


def process_aemo_region(region: str) -> tuple[pd.DataFrame, dict]:
    """下载并聚合 2024-01 至 2025-12 澳洲 AEMO 指定州 5 分钟数据为逐小时表。"""
    market_key = f"AEMO_{region}"
    raw_dir = RAW_DIR / f"aemo_{region.lower()}"
    print(f"\n=== 下载与处理澳洲 {market_key} (2024–2025) ===")
    frames: list[pd.DataFrame] = []
    failed_months: list[str] = []

    for year in (2024, 2025):
        for month in range(1, 13):
            ym = f"{year}{month:02d}"
            url = f"https://aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{ym}_{region}.csv"
            dest = raw_dir / f"PRICE_AND_DEMAND_{ym}_{region}.csv"
            try:
                fetch_url(url, dest)
                df_m = pd.read_csv(dest)
                frames.append(df_m)
                print(f"  {region} {ym}: {len(df_m)} 行 ({dest.stat().st_size / 1024:.1f} KB)")
            except Exception as err:
                failed_months.append(f"{ym}: {err}")
                print(f"  [失败] {region} {ym}: {err}")

    if failed_months:
        raise RuntimeError(f"{market_key} 部分月份下载失败: {failed_months}")

    raw = pd.concat(frames, ignore_index=True)
    raw["SETTLEMENTDATE"] = pd.to_datetime(raw["SETTLEMENTDATE"])
    # AEMO 结算时间为 5 分钟区间结束点，减 5 分钟得到区间起始点后再按小时归属
    raw["ts_start"] = raw["SETTLEMENTDATE"] - pd.Timedelta(minutes=5)
    raw["hour"] = raw["ts_start"].dt.floor("h")
    raw["RRP"] = pd.to_numeric(raw["RRP"], errors="coerce")
    raw["TOTALDEMAND"] = pd.to_numeric(raw["TOTALDEMAND"], errors="coerce")

    raw = raw.drop_duplicates(subset=["SETTLEMENTDATE"]).sort_values("SETTLEMENTDATE")

    hourly = raw.groupby("hour").agg(
        price=("RRP", "mean"),
        price_min=("RRP", "min"),
        price_max=("RRP", "max"),
        demand=("TOTALDEMAND", "mean"),
        n_intervals=("RRP", "count"),
    )

    full_idx = pd.date_range("2024-01-01 00:00:00", "2025-12-31 23:00:00", freq="h")
    hourly = hourly.reindex(full_idx)
    missing_hours = int(hourly["price"].isna().sum())
    if missing_hours > 0:
        hourly[["price", "price_min", "price_max", "demand"]] = (
            hourly[["price", "price_min", "price_max", "demand"]].ffill().bfill()
        )
        hourly["n_intervals"] = hourly["n_intervals"].fillna(0).astype(int)

    out_df = hourly.reset_index().rename(columns={"index": "timestamp"})
    out_path = PROCESSED / f"aemo_{region.lower()}_hourly_2024_2025.csv"
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    assert len(out_df) == 17544, f"{market_key} 行数应为 17544，实际为 {len(out_df)}"
    assert not out_df["price"].isna().any(), f"{market_key} 存在 NaN 电价"

    meta = {
        "market": market_key,
        "unit": "AUD/MWh",
        "raw_5min_rows": int(len(raw)),
        "total_hours": int(len(out_df)),
        "missing_hours_filled": missing_hours,
        "output_csv": str(out_path),
    }
    return out_df, meta


def process_energy_charts_bzn(bzn: str, market_key: str) -> tuple[pd.DataFrame, dict]:
    """下载并聚合 2024–2025 欧洲 Fraunhofer ISE 指定报价区（bzn）日前电价。"""
    slug = market_key.lower()
    raw_dir = RAW_DIR / slug
    print(f"\n=== 下载与处理欧洲 {market_key} (bzn={bzn}, 2024–2025) ===")
    windows = [
        ("2024_H1", "2023-12-31", "2024-07-02"),
        ("2024_H2", "2024-06-30", "2025-01-02"),
        ("2025_H1", "2024-12-31", "2025-07-02"),
        ("2025_H2", "2025-06-30", "2026-01-02"),
    ]
    records: list[tuple[int, float]] = []
    window_info: list[dict] = []

    for tag, start_d, end_d in windows:
        url = f"https://api.energy-charts.info/price?bzn={bzn}&start={start_d}&end={end_d}"
        dest = raw_dir / f"{slug}_{tag}.json"
        # 每次请求前间隔 1.5s 防 429 限流（若本地已缓存则立即返回）
        fetch_url(url, dest, retries=5, polite_delay=1.5)
        payload = json.loads(dest.read_text(encoding="utf-8"))
        ts_list = payload.get("unix_seconds", [])
        pr_list = payload.get("price", [])
        valid = [(int(t), float(p)) for t, p in zip(ts_list, pr_list) if p is not None]
        if len(ts_list) >= 2:
            diffs_min = sorted({int((ts_list[i + 1] - ts_list[i]) // 60) for i in range(len(ts_list) - 1)})
        else:
            diffs_min = []
        window_info.append({
            "window": tag,
            "raw_points": len(ts_list),
            "valid_points": len(valid),
            "step_minutes_observed": diffs_min,
        })
        print(f"  {market_key} {tag}: raw={len(ts_list)}, valid={len(valid)}, step_min={diffs_min}")
        records.extend(valid)

    raw = pd.DataFrame(records, columns=["unix_seconds", "price"])
    raw = raw.drop_duplicates(subset=["unix_seconds"]).sort_values("unix_seconds")
    raw["ts_utc"] = pd.to_datetime(raw["unix_seconds"], unit="s", utc=True)
    raw["hour_utc"] = raw["ts_utc"].dt.floor("h")

    hourly = raw.groupby("hour_utc").agg(
        price=("price", "mean"),
        price_min=("price", "min"),
        price_max=("price", "max"),
        n_intervals=("price", "count"),
    )

    full_idx_utc = pd.date_range("2024-01-01 00:00:00", "2025-12-31 23:00:00", freq="h", tz="UTC")
    hourly = hourly.reindex(full_idx_utc)
    missing_hours = int(hourly["price"].isna().sum())
    if missing_hours > 0:
        hourly[["price", "price_min", "price_max"]] = (
            hourly[["price", "price_min", "price_max"]].ffill().bfill()
        )
        hourly["n_intervals"] = hourly["n_intervals"].fillna(0).astype(int)

    out_df = hourly.reset_index().rename(columns={"index": "timestamp"})
    out_df["timestamp"] = out_df["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None)
    out_path = PROCESSED / f"{slug}_hourly_2024_2025.csv"
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    assert len(out_df) == 17544, f"{market_key} 行数应为 17544，实际为 {len(out_df)}"
    assert not out_df["price"].isna().any(), f"{market_key} 存在 NaN 电价"

    meta = {
        "market": market_key,
        "unit": "EUR/MWh",
        "windows": window_info,
        "total_hours": int(len(out_df)),
        "missing_hours_filled": missing_hours,
        "output_csv": str(out_path),
    }
    return out_df, meta


def compute_year_stats(df: pd.DataFrame, unit: str) -> dict:
    """分年份计算电价分布体检指标。"""
    df = df.copy()
    df["year"] = pd.to_datetime(df["timestamp"]).dt.year
    stats = {}
    for yr in (2024, 2025):
        sub = df[df["year"] == yr]["price"].to_numpy(dtype=float)
        stats[str(yr)] = {
            "hours": int(len(sub)),
            "unit": unit,
            "neg_hours": int(np.sum(sub < 0.0)),
            "neg_pct": round(float(100.0 * np.mean(sub < 0.0)), 2),
            "spike_gt300_hours": int(np.sum(sub > 300.0)),
            "min": round(float(np.min(sub)), 2),
            "p10": round(float(np.percentile(sub, 10)), 2),
            "p50": round(float(np.percentile(sub, 50)), 2),
            "mean": round(float(np.mean(sub)), 2),
            "p90": round(float(np.percentile(sub, 90)), 2),
            "max": round(float(np.max(sub)), 2),
        }
    return stats


def main() -> None:
    sa_df, sa_meta = process_aemo_region("SA1")
    vic_df, vic_meta = process_aemo_region("VIC1")
    de_df, de_meta = process_energy_charts_bzn("DE-LU", "DE_LU")
    nl_df, nl_meta = process_energy_charts_bzn("NL", "NL")

    profile = {
        "AEMO_SA1": {**sa_meta, "yearly_stats": compute_year_stats(sa_df, "AUD/MWh")},
        "AEMO_VIC1": {**vic_meta, "yearly_stats": compute_year_stats(vic_df, "AUD/MWh")},
        "DE_LU": {**de_meta, "yearly_stats": compute_year_stats(de_df, "EUR/MWh")},
        "NL": {**nl_meta, "yearly_stats": compute_year_stats(nl_df, "EUR/MWh")},
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    prof_path = RESULTS / "data_profile.json"
    prof_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 四市场数据体检总览 ===")
    for k, v in profile.items():
        y25 = v["yearly_stats"]["2025"]
        print(
            f"  {k:10s} | total={v['total_hours']} missing={v['missing_hours_filled']} | "
            f"2025: neg={y25['neg_pct']:5.2f}%, >300={y25['spike_gt300_hours']:3d}, "
            f"min={y25['min']:7.2f}, p50={y25['p50']:6.2f}, max={y25['max']:8.2f} {y25['unit']}"
        )
    print(f"\nSaved data profile to {prof_path}")


if __name__ == "__main__":
    main()

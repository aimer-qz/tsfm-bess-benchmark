"""步骤 3（Milestone 2）：跨洲 4 市场 × 8 选手 + 免预测 × 完整消融自动化横评。

评估市场（2025-01-01 至 2025-12-31，365 天 = 8,760 小时，严格零未来泄漏）：
- AEMO_SA1  (AUD/MWh)
- AEMO_VIC1 (AUD/MWh)
- DE_LU     (EUR/MWh)
- NL        (EUR/MWh)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from bess_physics import (
    MARKET_PARAMS,
    BessParams,
    simulate_forecast_schedule,
    simulate_no_forecast_adaptive,
)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

MARKETS: list[tuple[str, Path]] = [
    ("AEMO_SA1", PROCESSED / "aemo_sa1_hourly_2024_2025.csv"),
    ("AEMO_VIC1", PROCESSED / "aemo_vic1_hourly_2024_2025.csv"),
    ("DE_LU", PROCESSED / "de_lu_hourly_2024_2025.csv"),
    ("NL", PROCESSED / "nl_hourly_2024_2025.csv"),
]

CHRONOS_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DIST_MODELS = {
    "LightGBM-Quantile",
    "Chronos-Bolt-Tiny",
    "Chronos-Bolt-Mini",
    "Chronos-Bolt-Small",
}


def build_tabular_day_matrix(
    prices: np.ndarray,
    timestamps: pd.DatetimeIndex,
    day_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """构建第 day_idx 天（24h）严格因果特征矩阵 X(24, 26) 与目标 y(24,)。"""
    d_start = day_idx * 24
    y = prices[d_start : d_start + 24].astype(float)

    prev1 = prices[d_start - 24 : d_start]
    prev2 = prices[d_start - 48 : d_start - 24]
    prev3 = prices[d_start - 72 : d_start - 48]
    prev7 = prices[d_start - 168 : d_start - 144]
    week_hist = prices[d_start - 168 : d_start]

    yest_mean = float(np.mean(prev1))
    yest_min = float(np.min(prev1))
    yest_max = float(np.max(prev1))
    yest_std = float(np.std(prev1))
    yest_close = float(prev1[-1])
    yest_neg_frac = float(np.mean(prev1 < 0.0))
    wk_mean = float(np.mean(week_hist))
    wk_std = float(np.std(week_hist))

    ts0 = timestamps[d_start]
    dow = int(ts0.day_of_week)
    doy = int(ts0.day_of_year)
    dow_oh = [1.0 if i == dow else 0.0 for i in range(7)]
    yr_sin = float(np.sin(2.0 * np.pi * doy / 365.25))
    yr_cos = float(np.cos(2.0 * np.pi * doy / 365.25))

    rows = []
    for h in range(24):
        h_prev = (h - 1) % 24
        h_next = (h + 1) % 24
        hr_sin = float(np.sin(2.0 * np.pi * h / 24.0))
        hr_cos = float(np.cos(2.0 * np.pi * h / 24.0))
        rows.append([
            float(prev1[h]),
            float(prev2[h]),
            float(prev3[h]),
            float(prev7[h]),
            float(prev1[h_prev]),
            float(prev1[h_next]),
            yest_close,
            yest_mean,
            yest_min,
            yest_max,
            yest_std,
            yest_neg_frac,
            wk_mean,
            wk_std,
            *dow_oh,
            yr_sin,
            yr_cos,
            float(h),
            hr_sin,
            hr_cos,
        ])
    return np.asarray(rows, dtype=float), y


def prebuild_all_days(prices: np.ndarray, timestamps: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """预构造每日因果滞后特征表。"""
    n_days = len(prices) // 24
    X_days, y_days = [], []
    for d in range(n_days):
        if d < 7:
            X_days.append(np.zeros((24, 26), dtype=float))
            y_days.append(prices[d * 24 : (d + 1) * 24])
        else:
            xd, yd = build_tabular_day_matrix(prices, timestamps, d)
            X_days.append(xd)
            y_days.append(yd)
    return np.asarray(X_days, dtype=float), np.asarray(y_days, dtype=float)


def predict_seasonal_naive(prices: np.ndarray, timestamps: pd.DatetimeIndex, eval_start_day: int, n_eval_days: int) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    preds = []
    for d in range(eval_start_day, eval_start_day + n_eval_days):
        s = d * 24
        dow = int(timestamps[s].day_of_week)
        if dow in (0, 5, 6):
            preds.append(prices[s - 168 : s - 144])
        else:
            preds.append(prices[s - 24 : s])
    return np.concatenate(preds).astype(float), float(time.perf_counter() - t0)


def predict_lear_ridge(
    X_days: np.ndarray,
    y_days: np.ndarray,
    eval_start_day: int,
    n_eval_days: int,
    retrain_every: int = 14,
    train_window_days: int = 358,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    preds = np.zeros((n_eval_days, 24), dtype=float)
    models = None
    alphas = np.array([0.1, 1.0, 10.0, 100.0, 1000.0])

    for i in range(n_eval_days):
        d = eval_start_day + i
        if i % retrain_every == 0 or models is None:
            tr_start = max(7, d - train_window_days)
            models = []
            for h in range(24):
                Xh = X_days[tr_start:d, h, :-3]
                yh = y_days[tr_start:d, h]
                mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
                mdl.fit(Xh, yh)
                models.append(mdl)
        for h in range(24):
            preds[i, h] = float(models[h].predict(X_days[d : d + 1, h, :-3])[0])

    return preds.reshape(-1), float(time.perf_counter() - t0)


def predict_lightgbm_point(
    X_days: np.ndarray,
    y_days: np.ndarray,
    eval_start_day: int,
    n_eval_days: int,
    retrain_every: int = 14,
    train_window_days: int = 358,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    preds = np.zeros((n_eval_days, 24), dtype=float)
    model = None

    for i in range(n_eval_days):
        d = eval_start_day + i
        if i % retrain_every == 0 or model is None:
            tr_start = max(7, d - train_window_days)
            X_tr = X_days[tr_start:d].reshape(-1, X_days.shape[-1])
            y_tr = y_days[tr_start:d].reshape(-1)
            model = lgb.LGBMRegressor(
                n_estimators=260,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                n_jobs=4,
                random_state=42,
                verbosity=-1,
            )
            model.fit(X_tr, y_tr)
        preds[i] = model.predict(X_days[d])

    return preds.reshape(-1), float(time.perf_counter() - t0)


def predict_lightgbm_quantile(
    X_days: np.ndarray,
    y_days: np.ndarray,
    eval_start_day: int,
    n_eval_days: int,
    retrain_every: int = 14,
    train_window_days: int = 358,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """滚动训练 alpha=0.1, 0.5, 0.9 三分位 LightGBM 模型，作为传统概率基线。"""
    t0 = time.perf_counter()
    q_preds = {0.1: np.zeros((n_eval_days, 24)), 0.5: np.zeros((n_eval_days, 24)), 0.9: np.zeros((n_eval_days, 24))}
    models: dict[float, lgb.LGBMRegressor] = {}

    for i in range(n_eval_days):
        d = eval_start_day + i
        if i % retrain_every == 0 or not models:
            tr_start = max(7, d - train_window_days)
            X_tr = X_days[tr_start:d].reshape(-1, X_days.shape[-1])
            y_tr = y_days[tr_start:d].reshape(-1)
            for alpha in (0.1, 0.5, 0.9):
                mdl = lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=alpha,
                    n_estimators=260,
                    learning_rate=0.05,
                    num_leaves=31,
                    min_child_samples=20,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    n_jobs=4,
                    random_state=42,
                    verbosity=-1,
                )
                mdl.fit(X_tr, y_tr)
                models[alpha] = mdl
        for alpha in (0.1, 0.5, 0.9):
            q_preds[alpha][i] = models[alpha].predict(X_days[d])

    dt = time.perf_counter() - t0
    stacked = np.stack([q_preds[0.1].reshape(-1), q_preds[0.5].reshape(-1), q_preds[0.9].reshape(-1)], axis=-1)
    # 防止极少见的分位线交叉
    stacked = np.sort(stacked, axis=-1)
    q10, q50, q90 = stacked[:, 0], stacked[:, 1], stacked[:, 2]
    p_exp = 0.25 * q10 + 0.50 * q50 + 0.25 * q90
    return q10, q50, q90, p_exp, float(dt)


def predict_chronos_bolt(
    model_id: str,
    prices: np.ndarray,
    eval_start_day: int,
    n_eval_days: int,
    context_len: int = 512,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """GPU 离线零样本推理 9 分位 (0.1..0.9)，返回 q10, q50, q90, p_exp, runtime_sec。"""
    pipe = BaseChronosPipeline.from_pretrained(
        model_id,
        device_map="cuda",
        dtype=torch.float32,
    )
    warm_ctx = torch.tensor(prices[eval_start_day * 24 - context_len : eval_start_day * 24], dtype=torch.float32)
    with torch.no_grad():
        pipe.predict_quantiles(inputs=[warm_ctx], prediction_length=24, quantile_levels=CHRONOS_QUANTILES)
    torch.cuda.synchronize()

    contexts = [
        torch.tensor(prices[(eval_start_day + i) * 24 - context_len : (eval_start_day + i) * 24], dtype=torch.float32)
        for i in range(n_eval_days)
    ]

    def _run_batched(bs: int) -> tuple[list[np.ndarray], float]:
        t0 = time.perf_counter()
        chunks = []
        with torch.no_grad():
            for start in range(0, n_eval_days, bs):
                batch = contexts[start : start + bs]
                q, _ = pipe.predict_quantiles(
                    inputs=batch,
                    prediction_length=24,
                    quantile_levels=CHRONOS_QUANTILES,
                )
                chunks.append(q.detach().cpu().numpy())  # (B, 24, 9)
        torch.cuda.synchronize()
        return chunks, float(time.perf_counter() - t0)

    try:
        q_chunks, dt = _run_batched(batch_size)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print(f"  [CUDA OOM 回退] {model_id} batch_size 降至 16", flush=True)
        q_chunks, dt = _run_batched(16)

    del pipe
    torch.cuda.empty_cache()

    q_all = np.concatenate(q_chunks, axis=0).reshape(-1, len(CHRONOS_QUANTILES)).astype(float)
    q_all = np.sort(q_all, axis=-1)
    q10 = q_all[:, 0]
    q50 = q_all[:, 4]
    q90 = q_all[:, 8]
    p_exp = np.mean(q_all, axis=-1)
    return q10, q50, q90, p_exp, dt


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算预测点误差（MAE, RMSE, sMAPE）及极端电价识别率。"""
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    smape = float(100.0 * np.mean(2.0 * np.abs(err) / (np.abs(y_pred) + np.abs(y_true) + 1e-6)))

    t_neg = y_true < 0.0
    p_neg = y_pred < 0.0
    tp_n = int(np.sum(t_neg & p_neg))
    fp_n = int(np.sum((~t_neg) & p_neg))
    fn_n = int(np.sum(t_neg & (~p_neg)))
    denom = 2 * tp_n + fp_n + fn_n
    neg_f1 = float(100.0 * (2 * tp_n / denom)) if denom > 0 else 0.0

    t_spk = y_true > 300.0
    n_spk = int(np.sum(t_spk))
    spk_rec = float(100.0 * np.sum(t_spk & (y_pred > 300.0)) / n_spk) if n_spk > 0 else None

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "smape_pct": round(smape, 2),
        "neg_price_f1_pct": round(neg_f1, 2),
        "n_spikes_gt300": n_spk,
        "spike_recall_gt300_pct": round(spk_rec, 2) if spk_rec is not None else None,
    }


ALL_FORECAST_MODELS = [
    "Perfect-Oracle",
    "Seasonal-Naive",
    "LEAR-Ridge",
    "LightGBM",
    "LightGBM-Quantile",
    "Chronos-Bolt-Tiny",
    "Chronos-Bolt-Mini",
    "Chronos-Bolt-Small",
]


def _load_cached_forecasts(
    market_key: str,
    y_true: np.ndarray,
) -> dict[str, dict] | None:
    """从已有 npz 与 summary CSV 中复用各模型的预测数组与推理耗时，避免重跑 GPU/树训练。"""
    npz_path = RESULTS / f"m2_predictions_{market_key.lower()}.npz"
    csv_path = RESULTS / "milestone2_summary.csv"
    if not npz_path.exists():
        return None
    time_map: dict[str, float] = {}
    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        sub = old_df[old_df["market"] == market_key]
        for _, r in sub.iterrows():
            time_map[str(r["model"])] = float(r["infer_time_sec"])

    with np.load(npz_path, allow_pickle=True) as npz:
        if "real_price" not in npz or len(npz["real_price"]) != len(y_true):
            return None
        if float(np.max(np.abs(npz["real_price"] - y_true))) > 1e-6:
            return None
        cached: dict[str, dict] = {}
        for m in ALL_FORECAST_MODELS:
            pk = f"{m}__pred"
            if pk not in npz:
                return None
            pred = npz[pk].astype(float)
            dist = None
            if m in DIST_MODELS:
                for dk in ("q10", "q90", "p_exp"):
                    if f"{m}__{dk}" not in npz:
                        return None
                dist = {
                    "q10": npz[f"{m}__q10"].astype(float),
                    "q50": pred,
                    "q90": npz[f"{m}__q90"].astype(float),
                    "p_exp": npz[f"{m}__p_exp"].astype(float),
                }
            cached[m] = {"pred": pred, "time_sec": time_map.get(m, 0.0), "dist": dist}
    return cached


def run_market(market_key: str, csv_path: Path, params: BessParams, reuse_preds: bool = False) -> dict:
    print(f"\n====================================================", flush=True)
    print(f"运行 Milestone 2 市场横评: {market_key} ({csv_path.name})", flush=True)
    print(f"====================================================", flush=True)

    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    prices = df["price"].to_numpy(dtype=float)
    timestamps = pd.DatetimeIndex(df["timestamp"])

    eval_mask = timestamps >= pd.Timestamp("2025-01-01 00:00:00")
    eval_start_idx = int(np.argmax(eval_mask))
    assert eval_start_idx == 8784, f"Expected 8784, got {eval_start_idx}"
    eval_start_day = eval_start_idx // 24
    n_eval_hours = len(prices) - eval_start_idx
    assert n_eval_hours == 8760
    n_eval_days = n_eval_hours // 24
    y_true = prices[eval_start_idx:]

    forecasts = _load_cached_forecasts(market_key, y_true) if reuse_preds else None
    if forecasts is not None:
        print("  [复用缓存] 已加载 8 模型 2025 全年预测数组与原始推理耗时，直接重跑调度求解。", flush=True)
    else:
        print("  1) 构造滞后因果特征表...", flush=True)
        X_days, y_days = prebuild_all_days(prices, timestamps)

        forecasts = {}
        forecasts["Perfect-Oracle"] = {"pred": y_true.copy(), "time_sec": 0.0, "dist": None}

        print("  2) Seasonal-Naive...", flush=True)
        p_sn, t_sn = predict_seasonal_naive(prices, timestamps, eval_start_day, n_eval_days)
        forecasts["Seasonal-Naive"] = {"pred": p_sn, "time_sec": t_sn, "dist": None}

        print("  3) LEAR-Ridge (14天重训)...", flush=True)
        p_lear, t_lear = predict_lear_ridge(X_days, y_days, eval_start_day, n_eval_days)
        forecasts["LEAR-Ridge"] = {"pred": p_lear, "time_sec": t_lear, "dist": None}

        print("  4) LightGBM (MSE 点预测)...", flush=True)
        p_lgb, t_lgb = predict_lightgbm_point(X_days, y_days, eval_start_day, n_eval_days)
        forecasts["LightGBM"] = {"pred": p_lgb, "time_sec": t_lgb, "dist": None}

        print("  5) LightGBM-Quantile (q10/q50/q90)...", flush=True)
        lq10, lq50, lq90, lexp, t_lgbq = predict_lightgbm_quantile(X_days, y_days, eval_start_day, n_eval_days)
        forecasts["LightGBM-Quantile"] = {
            "pred": lq50,
            "time_sec": t_lgbq,
            "dist": {"q10": lq10, "q50": lq50, "q90": lq90, "p_exp": lexp},
        }

        for tag, hf_id in [
            ("Chronos-Bolt-Tiny", "amazon/chronos-bolt-tiny"),
            ("Chronos-Bolt-Mini", "amazon/chronos-bolt-mini"),
            ("Chronos-Bolt-Small", "amazon/chronos-bolt-small"),
        ]:
            print(f"  6) GPU 零样本推理 {tag} ({hf_id})...", flush=True)
            q10, q50, q90, p_exp, dt = predict_chronos_bolt(hf_id, prices, eval_start_day, n_eval_days)
            forecasts[tag] = {
                "pred": q50,
                "time_sec": dt,
                "dist": {"q10": q10, "q50": q50, "q90": q90, "p_exp": p_exp},
            }

    # 先求 Perfect-Oracle 的上限表现（naive, linear_deg, pidd_full）
    oracle_runs = {}
    for mode in ("naive", "linear_deg", "pidd_full"):
        met, pc, pd_out, soc = simulate_forecast_schedule(
            y_true, y_true, prices, eval_start_idx, params, mode=mode, dist_info=None
        )
        oracle_runs[mode] = (met, pc, pd_out, soc)

    oracle_best_net = max(oracle_runs[m][0]["true_net_profit"] for m in oracle_runs)
    print(
        "  [参考上限] Perfect-Oracle 净利: "
        + ", ".join(f"{m}={oracle_runs[m][0]['true_net_profit']:.1f}" for m in ("naive", "linear_deg", "pidd_full")),
        flush=True,
    )

    records = []
    ablation_records = []
    traj_store: dict[str, np.ndarray] = {
        "timestamps": timestamps[eval_start_idx:].astype(str).to_numpy(),
        "real_price": y_true,
    }

    for model_name, info in forecasts.items():
        pred = info["pred"]
        dist = info["dist"]
        has_dist = dist is not None
        f_met = forecast_metrics(y_true, pred)

        traj_store[f"{model_name}__pred"] = pred
        if dist is not None:
            traj_store[f"{model_name}__q10"] = dist["q10"]
            traj_store[f"{model_name}__q90"] = dist["q90"]
            traj_store[f"{model_name}__p_exp"] = dist["p_exp"]

        modes_to_run = (
            ("naive", "linear_deg", "pidd_m1", "pidd_m12", "pidd_full")
            if model_name in DIST_MODELS
            else ("naive", "linear_deg", "pidd_full")
        )

        print(f"  -> 调度求解 {model_name} ({'/'.join(modes_to_run)})...", flush=True)
        for mode in modes_to_run:
            if model_name == "Perfect-Oracle":
                e_met, _, _, soc = oracle_runs[mode]
            else:
                e_met, _, _, soc = simulate_forecast_schedule(
                    pred, y_true, prices, eval_start_idx, params, mode=mode, dist_info=dist
                )

            cap_vs_best = (
                round(100.0 * e_met["true_net_profit"] / oracle_best_net, 2)
                if oracle_best_net > 100.0
                else None
            )
            gap_to_best = round(e_met["true_net_profit"] - oracle_best_net, 2)

            row = {
                "market": market_key,
                "currency": params.currency,
                "model": model_name,
                "has_dist_info": has_dist,
                "dispatch_mode": mode,
                "infer_time_sec": round(info["time_sec"], 3),
                **f_met,
                "gross_profit": e_met["gross_profit"],
                "cyclic_aging_cost": e_met["cyclic_aging_cost"],
                "operating_profit_ex_cal": e_met["operating_profit_ex_cal"],
                "calendar_aging_cost": e_met["calendar_aging_cost"],
                "min_possible_cal_cost": e_met["min_possible_cal_cost"],
                "excess_cal_cost": e_met["excess_cal_cost"],
                "true_net_profit": e_met["true_net_profit"],
                "total_soh_fade_pct": e_met["total_soh_fade_pct"],
                "efc": e_met["efc"],
                "high_soc_pct": e_met["high_soc_pct"],
                "loss_days_pct": e_met["loss_days_pct"],
                "max_drawdown": e_met["max_drawdown"],
                "neg_price_charge_mwh": e_met["neg_price_charge_mwh"],
                "neg_price_revenue": e_met["neg_price_revenue"],
                "green_mwh_per_soh_pct": e_met["green_mwh_per_soh_pct"],
                "breakeven_cap_fom10k": e_met["breakeven_cap_fom10k"],
                "breakeven_cap_fom20k": e_met["breakeven_cap_fom20k"],
                "capture_vs_oracle_best_pct": cap_vs_best,
                "gap_to_oracle_best": gap_to_best,
            }

            if mode in ("naive", "linear_deg", "pidd_full"):
                records.append(row)
            if model_name in DIST_MODELS:
                ablation_records.append(row)

            traj_store[f"{model_name}__{mode}__soc"] = soc
            traj_store[f"{model_name}__{mode}__daily_net"] = e_met["daily_net"]

    # 免预测物理对照
    print("  7) 模拟免预测自适应休眠策略 No-Forecast-Adaptive...", flush=True)
    t0 = time.perf_counter()
    nf_met, _, _, nf_soc = simulate_no_forecast_adaptive(y_true, prices, eval_start_idx, params)
    nf_time = time.perf_counter() - t0
    cap_nf = round(100.0 * nf_met["true_net_profit"] / oracle_best_net, 2) if oracle_best_net > 100.0 else None
    records.append({
        "market": market_key,
        "currency": params.currency,
        "model": "No-Forecast-Adaptive",
        "has_dist_info": False,
        "dispatch_mode": "adaptive_threshold",
        "infer_time_sec": round(nf_time, 3),
        "mae": None,
        "rmse": None,
        "smape_pct": None,
        "neg_price_f1_pct": None,
        "n_spikes_gt300": int(np.sum(y_true > 300.0)),
        "spike_recall_gt300_pct": None,
        "gross_profit": nf_met["gross_profit"],
        "cyclic_aging_cost": nf_met["cyclic_aging_cost"],
        "operating_profit_ex_cal": nf_met["operating_profit_ex_cal"],
        "calendar_aging_cost": nf_met["calendar_aging_cost"],
        "min_possible_cal_cost": nf_met["min_possible_cal_cost"],
        "excess_cal_cost": nf_met["excess_cal_cost"],
        "true_net_profit": nf_met["true_net_profit"],
        "total_soh_fade_pct": nf_met["total_soh_fade_pct"],
        "efc": nf_met["efc"],
        "high_soc_pct": nf_met["high_soc_pct"],
        "loss_days_pct": nf_met["loss_days_pct"],
        "max_drawdown": nf_met["max_drawdown"],
        "neg_price_charge_mwh": nf_met["neg_price_charge_mwh"],
        "neg_price_revenue": nf_met["neg_price_revenue"],
        "green_mwh_per_soh_pct": nf_met["green_mwh_per_soh_pct"],
        "breakeven_cap_fom10k": nf_met["breakeven_cap_fom10k"],
        "breakeven_cap_fom20k": nf_met["breakeven_cap_fom20k"],
        "capture_vs_oracle_best_pct": cap_nf,
        "gap_to_oracle_best": round(nf_met["true_net_profit"] - oracle_best_net, 2),
    })
    traj_store["No-Forecast-Adaptive__soc"] = nf_soc
    traj_store["No-Forecast-Adaptive__daily_net"] = nf_met["daily_net"]

    npz_path = RESULTS / f"m2_predictions_{market_key.lower()}.npz"
    np.savez_compressed(npz_path, **traj_store)
    print(f"  Saved trajectories to {npz_path}", flush=True)

    return {
        "market": market_key,
        "currency": params.currency,
        "oracle_best_net": round(oracle_best_net, 2),
        "records": records,
        "ablation_records": ablation_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 2 跨洲 4 市场横评与消融")
    parser.add_argument("--reuse-preds", action="store_true", help="复用已缓存预测数组仅重跑调度与消融")
    args = parser.parse_args()

    t_all = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)

    all_records = []
    all_ablation = []
    markets_meta = {}

    for market_key, csv_path in MARKETS:
        res = run_market(market_key, csv_path, MARKET_PARAMS[market_key], reuse_preds=args.reuse_preds)
        all_records.extend(res["records"])
        all_ablation.extend(res["ablation_records"])
        markets_meta[market_key] = {
            "currency": res["currency"],
            "oracle_best_net": res["oracle_best_net"],
        }

    df_main = pd.DataFrame(all_records)
    df_abl = pd.DataFrame(all_ablation)

    main_csv = RESULTS / "milestone2_summary.csv"
    abl_csv = RESULTS / "milestone2_ablation.csv"
    main_json = RESULTS / "milestone2_summary.json"

    df_main.to_csv(main_csv, index=False)
    df_abl.to_csv(abl_csv, index=False)
    main_json.write_text(
        json.dumps(
            {
                "eval_period": "2025-01-01 to 2025-12-31 (365 days / 8760 hours per market)",
                "markets": markets_meta,
                "records": all_records,
                "ablation_records": all_ablation,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"\n全部 4 市场横评完成，总耗时 {time.perf_counter() - t_all:.1f}s")
    print("\n=== 主战报核心对比（pidd_full vs linear_deg vs naive）===")
    cols = [
        "market", "model", "dispatch_mode", "mae", "neg_price_f1_pct",
        "gross_profit", "operating_profit_ex_cal", "excess_cal_cost",
        "true_net_profit", "efc", "high_soc_pct",
    ]
    print(df_main[cols].to_string(index=False))
    print(f"\nSaved {main_csv}, {abl_csv}, {main_json}")


if __name__ == "__main__":
    main()

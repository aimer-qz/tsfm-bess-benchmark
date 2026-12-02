"""步骤 5（Milestone 3）：澳洲双市场（AEMO_SA1 / AEMO_VIC1）全网负荷外生特征与 Chronos 残差融合实验。

核心内容（严格因果零未来泄漏）：
1. 补推 2024 年 Chronos-Bolt-Mini 历史零样本 9 分位预测（缓存至 results/m3_chronos_mini_2024_*.npz）并跑 2024 物理对照；
2. 在 2025 全年（8,760h）对比三档外生负荷信号（纯滞后 LagDemand / 2.5%误差日前预调度 DayAheadDemand / 0%无噪声 OracleDemand）；
3. 实现零样本大模型 + 物理负荷残差修正融合器（Chronos-Mini + DemandFusion），检验极端尖峰召回率与下游储能真实净收益改善。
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

from bess_physics import MARKET_PARAMS, BessParams, simulate_forecast_schedule

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

MARKETS: list[tuple[str, Path]] = [
    ("AEMO_SA1", PROCESSED / "aemo_sa1_hourly_2024_2025.csv"),
    ("AEMO_VIC1", PROCESSED / "aemo_vic1_hourly_2024_2025.csv"),
]

CHRONOS_QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CHRONOS_MODEL_ID = "amazon/chronos-bolt-mini"


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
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
    p_spk = y_pred > 300.0
    tp_s = int(np.sum(t_spk & p_spk))
    fp_s = int(np.sum((~t_spk) & p_spk))
    spk_rec = float(100.0 * tp_s / n_spk) if n_spk > 0 else 0.0
    spk_prec = float(100.0 * tp_s / (tp_s + fp_s)) if (tp_s + fp_s) > 0 else 0.0

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "smape_pct": round(smape, 2),
        "neg_price_f1_pct": round(neg_f1, 2),
        "n_spikes_gt300": n_spk,
        "spike_recall_gt300_pct": round(spk_rec, 2),
        "spike_precision_gt300_pct": round(spk_prec, 2),
    }


def load_or_infer_chronos_2024(
    market_key: str,
    prices: np.ndarray,
    start_day_2024: int = 22,
    n_days_2024: int = 344,
    context_len: int = 512,
    batch_size: int = 32,
) -> tuple[dict[str, np.ndarray], float]:
    """加载或 GPU 补推 2024 历史期（第 22..365 天，共 344 天=8,256h）Chronos-Bolt-Mini 9分位预测。"""
    cache_path = RESULTS / f"m3_chronos_mini_2024_{market_key.lower()}.npz"
    eval_start_h = start_day_2024 * 24
    y_2024_sub = prices[eval_start_h : (start_day_2024 + n_days_2024) * 24]

    if cache_path.exists():
        with np.load(cache_path, allow_pickle=True) as npz:
            if len(npz["real_price"]) == len(y_2024_sub) and np.max(np.abs(npz["real_price"] - y_2024_sub)) < 1e-6:
                dist = {
                    "q10": npz["q10"].astype(float),
                    "q50": npz["q50"].astype(float),
                    "q90": npz["q90"].astype(float),
                    "p_exp": npz["p_exp"].astype(float),
                }
                return dist, float(npz["infer_time_sec"])

    print(f"  [GPU 推理] {market_key} 2024 历史期 ({n_days_2024}天) {CHRONOS_MODEL_ID}...", flush=True)
    pipe = BaseChronosPipeline.from_pretrained(CHRONOS_MODEL_ID, device_map="cuda", dtype=torch.float32)
    warm_ctx = torch.tensor(prices[eval_start_h - context_len : eval_start_h], dtype=torch.float32)
    with torch.no_grad():
        pipe.predict_quantiles(inputs=[warm_ctx], prediction_length=24, quantile_levels=CHRONOS_QUANTILES)
    torch.cuda.synchronize()

    contexts = [
        torch.tensor(prices[(start_day_2024 + i) * 24 - context_len : (start_day_2024 + i) * 24], dtype=torch.float32)
        for i in range(n_days_2024)
    ]

    t0 = time.perf_counter()
    chunks = []
    with torch.no_grad():
        for start in range(0, n_days_2024, batch_size):
            q, _ = pipe.predict_quantiles(
                inputs=contexts[start : start + batch_size],
                prediction_length=24,
                quantile_levels=CHRONOS_QUANTILES,
            )
            chunks.append(q.detach().cpu().numpy())
    torch.cuda.synchronize()
    dt = float(time.perf_counter() - t0)

    del pipe
    torch.cuda.empty_cache()

    q_all = np.concatenate(chunks, axis=0).reshape(-1, len(CHRONOS_QUANTILES)).astype(float)
    q_all = np.sort(q_all, axis=-1)
    q10 = q_all[:, 0]
    q50 = q_all[:, 4]
    q90 = q_all[:, 8]
    p_exp = np.mean(q_all, axis=-1)

    np.savez_compressed(
        cache_path,
        real_price=y_2024_sub,
        q10=q10,
        q50=q50,
        q90=q90,
        p_exp=p_exp,
        infer_time_sec=np.array(dt, dtype=float),
    )
    print(f"  [缓存完成] {cache_path.name} ({dt:.3f}s)", flush=True)
    return {"q10": q10, "q50": q50, "q90": q90, "p_exp": p_exp}, dt


def build_exog_day_matrix(
    prices: np.ndarray,
    demand_true: np.ndarray,
    demand_target: np.ndarray | None,
    timestamps: pd.DatetimeIndex,
    day_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """构建第 day_idx 天（24h）严格因果价格+全网负荷特征矩阵 X(24, F) 与目标 y(24,)。

    - 若 demand_target is None -> 仅使用过去滞后负荷（LagDemand）；
    - 若传入 demand_target -> 额外融入目标日负荷（DayAhead 2.5% 或 Oracle 0%），
      超载阈值 d_p85 与 d_std 严格仅从当天 00:00 前过去 30 天真实历史负荷计算。
    """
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

    # 严格过去滞后真实负荷
    d_prev1 = demand_true[d_start - 24 : d_start]
    d_prev2 = demand_true[d_start - 48 : d_start - 24]
    d_prev7 = demand_true[d_start - 168 : d_start - 144]
    d_hist30 = demand_true[max(0, d_start - 720) : d_start]
    d_p85 = float(np.percentile(d_hist30, 85))
    d_p95 = float(np.percentile(d_hist30, 95))
    d_hmean = float(np.mean(d_hist30))
    d_hstd = max(float(np.std(d_hist30)), 1.0)

    d_yest_mean = float(np.mean(d_prev1))
    d_yest_max = float(np.max(d_prev1))
    d_yest_min = float(np.min(d_prev1))

    if demand_target is not None:
        d_tgt = demand_target[d_start : d_start + 24]
        d_tgt_mean = float(np.mean(d_tgt))
        d_tgt_max = float(np.max(d_tgt))
    else:
        d_tgt = None
        d_tgt_mean = 0.0
        d_tgt_max = 0.0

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

        # 滞后负荷相对 30 天 P85 的有界超载指示
        dp1_h = float(d_prev1[h])
        z_lag_ov = float(np.clip((dp1_h - d_p85) / d_hstd, 0.0, 4.0))

        feat = [
            # 基础价格特征（26 维，与 M2 保持一致结构）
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
            # 严格过去滞后负荷特征（9 维）
            dp1_h / d_hmean,
            float(d_prev2[h]) / d_hmean,
            float(d_prev7[h]) / d_hmean,
            d_yest_mean / d_hmean,
            d_yest_max / d_hmean,
            d_yest_min / d_hmean,
            (dp1_h - float(d_prev1[h_prev])) / d_hstd,
            z_lag_ov,
            z_lag_ov * min(z_lag_ov, 3.0),
        ]

        if d_tgt is not None:
            dt_h = float(d_tgt[h])
            dt_prev = float(d_tgt[h - 1]) if h > 0 else float(d_prev1[-1])
            z_tgt_mean = (dt_h - d_hmean) / d_hstd
            z_tgt_ov85 = float(np.clip((dt_h - d_p85) / d_hstd, 0.0, 4.0))
            z_tgt_ov95 = float(np.clip((dt_h - d_p95) / d_hstd, 0.0, 4.0))
            feat.extend([
                dt_h / d_hmean,
                z_tgt_mean,
                (dt_h - dp1_h) / d_hstd,
                (dt_h - dt_prev) / d_hstd,
                d_tgt_mean / d_hmean,
                d_tgt_max / d_hmean,
                z_tgt_ov85,
                z_tgt_ov85 * min(z_tgt_ov85, 3.0),
                z_tgt_ov95,
            ])

        feat.extend([*dow_oh, yr_sin, yr_cos, float(h), hr_sin, hr_cos])
        rows.append(feat)

    return np.asarray(rows, dtype=float), y


def prebuild_exog_days(
    prices: np.ndarray,
    demand_true: np.ndarray,
    demand_target: np.ndarray | None,
    timestamps: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray]:
    n_days = len(prices) // 24
    X_days, y_days = [], []
    # 先用第 7 天测特征维度
    probe_x, _ = build_exog_day_matrix(prices, demand_true, demand_target, timestamps, 7)
    n_feat = probe_x.shape[1]
    for d in range(n_days):
        if d < 7:
            X_days.append(np.zeros((24, n_feat), dtype=float))
            y_days.append(prices[d * 24 : (d + 1) * 24])
        else:
            xd, yd = build_exog_day_matrix(prices, demand_true, demand_target, timestamps, d)
            X_days.append(xd)
            y_days.append(yd)
    return np.asarray(X_days, dtype=float), np.asarray(y_days, dtype=float)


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
    alphas = np.array([1.0, 10.0, 100.0, 1000.0, 5000.0])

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


def predict_lgbm_quantile_exog(
    X_days: np.ndarray,
    y_days: np.ndarray,
    eval_start_day: int,
    n_eval_days: int,
    retrain_every: int = 14,
    train_window_days: int = 358,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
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
    stacked = np.sort(stacked, axis=-1)
    q10, q50, q90 = stacked[:, 0], stacked[:, 1], stacked[:, 2]
    p_exp = 0.25 * q10 + 0.50 * q50 + 0.25 * q90
    return q10, q50, q90, p_exp, float(dt)


def predict_chronos_demand_fusion(
    demand_true: np.ndarray,
    demand_target: np.ndarray | None,
    y_days: np.ndarray,
    timestamps: pd.DatetimeIndex,
    chronos_2024: dict[str, np.ndarray],
    chronos_2025: dict[str, np.ndarray],
    start_day_2024: int = 22,
    eval_start_day: int = 366,
    n_eval_days: int = 365,
    retrain_every: int = 14,
    train_window_days: int = 344,
) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
    """零样本 Chronos-Bolt-Mini 期望底座 + 物理负荷非线性残差修正器（每 14 天重训，严格因果）。"""
    t0 = time.perf_counter()
    n_total_days = eval_start_day + n_eval_days  # 731

    # 对齐从 start_day_2024 (22) 到 n_total_days-1 (730) 的逐天 Chronos 分位信息
    n_2024_days = eval_start_day - start_day_2024  # 344
    q10_all = np.concatenate([chronos_2024["q10"], chronos_2025["q10"]]).reshape(n_2024_days + n_eval_days, 24)
    q50_all = np.concatenate([chronos_2024["q50"], chronos_2025["q50"]]).reshape(n_2024_days + n_eval_days, 24)
    q90_all = np.concatenate([chronos_2024["q90"], chronos_2025["q90"]]).reshape(n_2024_days + n_eval_days, 24)
    pexp_all = np.concatenate([chronos_2024["p_exp"], chronos_2025["p_exp"]]).reshape(n_2024_days + n_eval_days, 24)

    # 构造轻量化负荷+分位耦合残差特征矩阵（仅关注物理超载、价格分布与时段）
    X_res = []
    res_target = []
    for d in range(start_day_2024, n_total_days):
        idx = d - start_day_2024
        d_start = d * 24
        d_prev1 = demand_true[d_start - 24 : d_start]
        d_prev7 = demand_true[d_start - 168 : d_start - 144]
        d_hist30 = demand_true[max(0, d_start - 720) : d_start]
        d_p85 = float(np.percentile(d_hist30, 85))
        d_p95 = float(np.percentile(d_hist30, 95))
        d_mean = float(np.mean(d_hist30))
        d_std = max(float(np.std(d_hist30)), 1.0)

        p_prev1 = y_days[d - 1]
        p_yest_spk = float(np.max(p_prev1) > 300.0)
        ts0 = timestamps[d_start]
        dow = int(ts0.day_of_week)
        is_wknd = 1.0 if dow >= 5 else 0.0
        doy = int(ts0.day_of_year)
        yr_sin = float(np.sin(2.0 * np.pi * doy / 365.25))
        yr_cos = float(np.cos(2.0 * np.pi * doy / 365.25))

        d_tgt = demand_target[d_start : d_start + 24] if demand_target is not None else None
        rows_d = []
        for h in range(24):
            q10_h = float(q10_all[idx, h])
            q50_h = float(q50_all[idx, h])
            q90_h = float(q90_all[idx, h])
            pexp_h = float(pexp_all[idx, h])
            spread_up = max(0.0, q90_h - q50_h)
            spread_dn = max(0.0, q50_h - q10_h)

            dp1_h = float(d_prev1[h])
            z_lag_ov = float(np.clip((dp1_h - d_p85) / d_std, 0.0, 4.0))
            feat = [
                q10_h,
                q50_h,
                q90_h,
                pexp_h,
                spread_up,
                spread_dn,
                float(p_prev1[h]),
                p_yest_spk,
                (dp1_h - d_mean) / d_std,
                (dp1_h - float(d_prev7[h])) / d_std,
                z_lag_ov,
                z_lag_ov * min(z_lag_ov, 3.0),
                is_wknd,
                yr_sin,
                yr_cos,
            ]
            if d_tgt is not None:
                dt_h = float(d_tgt[h])
                dt_prev = float(d_tgt[h - 1]) if h > 0 else float(d_prev1[-1])
                z_ov85 = float(np.clip((dt_h - d_p85) / d_std, 0.0, 4.0))
                z_ov95 = float(np.clip((dt_h - d_p95) / d_std, 0.0, 4.0))
                feat.extend([
                    (dt_h - d_mean) / d_std,
                    (dt_h - dp1_h) / d_std,
                    (dt_h - dt_prev) / d_std,
                    z_ov85,
                    z_ov85 * min(z_ov85, 3.0),
                    z_ov95,
                    z_ov85 * np.log1p(spread_up),
                ])
            rows_d.append(feat)
        X_res.append(rows_d)
        res_target.append(y_days[d] - pexp_all[idx])

    X_res_arr = np.asarray(X_res, dtype=float)
    r_arr = np.asarray(res_target, dtype=float)

    alphas = np.array([10.0, 100.0, 1000.0, 5000.0, 20000.0])
    r_hat = np.zeros((n_eval_days, 24), dtype=float)
    models = None

    for i in range(n_eval_days):
        cur_idx = n_2024_days + i
        if i % retrain_every == 0 or models is None:
            tr_start = max(0, cur_idx - train_window_days)
            models = []
            for h in range(24):
                Xh = X_res_arr[tr_start:cur_idx, h, :]
                rh = r_arr[tr_start:cur_idx, h]
                mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas))
                mdl.fit(Xh, rh)
                models.append(mdl)
        for h in range(24):
            r_hat[i, h] = float(models[h].predict(X_res_arr[cur_idx : cur_idx + 1, h, :])[0])

    r_flat = r_hat.reshape(-1)
    p_fused = chronos_2025["p_exp"] + r_flat
    dist_shifted = {
        "q10": chronos_2025["q10"] + r_flat,
        "q50": chronos_2025["q50"] + r_flat,
        "q90": chronos_2025["q90"] + r_flat,
        "p_exp": p_fused,
    }
    return p_fused, dist_shifted, float(time.perf_counter() - t0)


def run_market(market_key: str, csv_path: Path, params: BessParams) -> tuple[list[dict], list[dict]]:
    print(f"\n====================================================", flush=True)
    print(f"运行 Milestone 3 负荷外生特征实验: {market_key}", flush=True)
    print(f"====================================================", flush=True)

    df = pd.read_csv(csv_path)
    assert len(df) == 17544
    assert int(df["demand"].isna().sum()) == 0 and int(df["price"].isna().sum()) == 0
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    prices = df["price"].to_numpy(dtype=float)
    demand_true = df["demand"].to_numpy(dtype=float)
    timestamps = pd.DatetimeIndex(df["timestamp"])

    corr_p = float(np.corrcoef(demand_true, prices)[0, 1])
    corr_spk = float(np.corrcoef(demand_true, (prices > 300.0).astype(float))[0, 1])
    print(f"  [数据核验] 17,544h 零缺失 | demand-price相关={corr_p:.3f} | demand-spike(>300)相关={corr_spk:.3f}", flush=True)

    # 2.5% 日前负荷预测误差模拟（固定种子，有界截断 [-8%, +8%]）
    rng = np.random.default_rng(42 if market_key == "AEMO_SA1" else 43)
    noise_rel = np.clip(rng.normal(0.0, 0.025, size=len(demand_true)), -0.08, 0.08)
    demand_da = demand_true * (1.0 + noise_rel)

    # 1. 加载已有 2025 基线预测并补推 2024 Chronos-Bolt-Mini
    npz_2025_path = RESULTS / f"m2_predictions_{market_key.lower()}.npz"
    with np.load(npz_2025_path, allow_pickle=True) as npz25:
        y_2025 = npz25["real_price"].astype(float)
        c25_dist = {
            "q10": npz25["Chronos-Bolt-Mini__q10"].astype(float),
            "q50": npz25["Chronos-Bolt-Mini__pred"].astype(float),
            "q90": npz25["Chronos-Bolt-Mini__q90"].astype(float),
            "p_exp": npz25["Chronos-Bolt-Mini__p_exp"].astype(float),
        }
        lear_base_pred = npz25["LEAR-Ridge__pred"].astype(float)
        lgbq_base_dist = {
            "q10": npz25["LightGBM-Quantile__q10"].astype(float),
            "q50": npz25["LightGBM-Quantile__pred"].astype(float),
            "q90": npz25["LightGBM-Quantile__q90"].astype(float),
            "p_exp": npz25["LightGBM-Quantile__p_exp"].astype(float),
        }

    eval_start_day = 366  # 2025-01-01
    eval_start_idx = eval_start_day * 24  # 8784
    n_eval_days = 365
    assert np.max(np.abs(y_2025 - prices[eval_start_idx:])) < 1e-6

    c24_dist, c24_time = load_or_infer_chronos_2024(market_key, prices)

    # 2024 年 Chronos-Bolt-Mini（344天）对照汇总
    start_2024_idx = 22 * 24
    y_2024_sub = prices[start_2024_idx:eval_start_idx]
    fmet_24 = forecast_metrics(y_2024_sub, c24_dist["q50"])
    rows_2024 = []
    for mode in ("naive", "linear_deg", "pidd_full"):
        emet, _, _, _ = simulate_forecast_schedule(
            c24_dist["q50"], y_2024_sub, prices, start_2024_idx, params, mode=mode, dist_info=c24_dist
        )
        rows_2024.append({
            "year": "2024_eval344d",
            "market": market_key,
            "currency": params.currency,
            "model": "Chronos-Bolt-Mini (2024 Historical)",
            "dispatch_mode": mode,
            "runtime_sec": round(c24_time, 3),
            **fmet_24,
            **{k: v for k, v in emet.items() if k != "daily_net"},
        })

    # 2. 构造 3 档特征表（2025年评估）
    X_lag, y_days = prebuild_exog_days(prices, demand_true, None, timestamps)
    X_da, _ = prebuild_exog_days(prices, demand_true, demand_da, timestamps)
    X_ora, _ = prebuild_exog_days(prices, demand_true, demand_true, timestamps)

    print("  -> 训练与推理 LEAR-Ridge (+Lag / +DayAhead 2.5% / +Oracle)...", flush=True)
    p_lear_lag, t_ll = predict_lear_ridge(X_lag, y_days, eval_start_day, n_eval_days)
    p_lear_da, t_ld = predict_lear_ridge(X_da, y_days, eval_start_day, n_eval_days)
    p_lear_ora, t_lo = predict_lear_ridge(X_ora, y_days, eval_start_day, n_eval_days)

    print("  -> 训练与推理 LightGBM-Quantile (+DayAhead 2.5%)...", flush=True)
    lq10_da, lq50_da, lq90_da, lexp_da, t_lgbd = predict_lgbm_quantile_exog(X_da, y_days, eval_start_day, n_eval_days)

    print("  -> 训练与推理 Chronos-Mini + 物理负荷残差融合 (+Lag / +DayAhead 2.5% / +Oracle)...", flush=True)
    p_fus_lag, d_fus_lag, t_fl = predict_chronos_demand_fusion(demand_true, None, y_days, timestamps, c24_dist, c25_dist)
    p_fus_da, d_fus_da, t_fd = predict_chronos_demand_fusion(demand_true, demand_da, y_days, timestamps, c24_dist, c25_dist)
    p_fus_ora, d_fus_ora, t_fo = predict_chronos_demand_fusion(demand_true, demand_true, y_days, timestamps, c24_dist, c25_dist)

    candidates = [
        ("Chronos-Bolt-Mini", "Price-Only", 0.3, c25_dist["q50"], c25_dist),
        ("Chronos-Mini + LagDemandFusion", "LagDemand", t_fl, p_fus_lag, d_fus_lag),
        ("Chronos-Mini + DayAheadFusion(2.5%)", "DayAhead(2.5%)", t_fd, p_fus_da, d_fus_da),
        ("Chronos-Mini + OracleFusion(0%)", "Oracle(0%)", t_fo, p_fus_ora, d_fus_ora),
        ("LEAR-Ridge", "Price-Only", 3.0, lear_base_pred, None),
        ("LEAR-Ridge + LagDemand", "LagDemand", t_ll, p_lear_lag, None),
        ("LEAR-Ridge + DayAhead(2.5%)", "DayAhead(2.5%)", t_ld, p_lear_da, None),
        ("LEAR-Ridge + Oracle(0%)", "Oracle(0%)", t_lo, p_lear_ora, None),
        ("LightGBM-Quantile", "Price-Only", 25.0, lgbq_base_dist["q50"], lgbq_base_dist),
        ("LightGBM-Q + DayAhead(2.5%)", "DayAhead(2.5%)", t_lgbd, lq50_da, {"q10": lq10_da, "q50": lq50_da, "q90": lq90_da, "p_exp": lexp_da}),
    ]

    rows_2025 = []
    for mdl_name, exog_tag, rt, pred_arr, dist_obj in candidates:
        f_met = forecast_metrics(y_2025, pred_arr)
        for mode in ("naive", "linear_deg", "pidd_full"):
            emet, _, _, _ = simulate_forecast_schedule(
                pred_arr, y_2025, prices, eval_start_idx, params, mode=mode, dist_info=dist_obj
            )
            rows_2025.append({
                "year": "2025",
                "market": market_key,
                "currency": params.currency,
                "model": mdl_name,
                "exog_level": exog_tag,
                "dispatch_mode": mode,
                "runtime_sec": round(rt, 3),
                "demand_price_corr": round(corr_p, 3),
                "demand_spike_corr": round(corr_spk, 3),
                **f_met,
                **{k: v for k, v in emet.items() if k != "daily_net"},
            })

    return rows_2025, rows_2024


def main() -> None:
    t_all = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_2025: list[dict] = []
    all_2024: list[dict] = []

    for mkt, csv_p in MARKETS:
        r25, r24 = run_market(mkt, csv_p, MARKET_PARAMS[mkt])
        all_2025.extend(r25)
        all_2024.extend(r24)

    df25 = pd.DataFrame(all_2025)
    df24 = pd.DataFrame(all_2024)

    csv_path = RESULTS / "m3_exog_demand_summary.csv"
    json_path = RESULTS / "m3_exog_demand_summary.json"
    df25.to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps({"results_2025": all_2025, "chronos_2024_check": all_2024}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n全部负荷外生特征实验完成，总耗时 {time.perf_counter() - t_all:.1f}s")
    pidd_view = df25[df25["dispatch_mode"] == "pidd_full"][[
        "market", "model", "mae", "neg_price_f1_pct", "spike_recall_gt300_pct",
        "spike_precision_gt300_pct", "true_net_profit", "neg_price_charge_mwh",
    ]]
    print("\n=== 2025 PIDD-Full 外生负荷增效横评 ===")
    print(pidd_view.to_string(index=False))
    print("\n=== 2024 Chronos-Bolt-Mini 对照 ===")
    print(df24[["market", "dispatch_mode", "mae", "spike_recall_gt300_pct", "true_net_profit", "neg_price_charge_mwh"]].to_string(index=False))


if __name__ == "__main__":
    main()

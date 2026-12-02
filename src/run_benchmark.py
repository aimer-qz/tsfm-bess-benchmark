"""步骤 4：2025 全年 7 选手双市场自动化横评流水线（严格零未来信息泄漏）。

评估市场：
- AEMO_SA1 (AUD/MWh)
- DE_LU    (EUR/MWh)

评测期：2025-01-01 00:00 至 2025-12-31 23:00（365 天 = 8,760 小时）
训练/上下文历史：2024-01-01 00:00 起（至少前 366 天 8,784 小时纯历史）
"""

from __future__ import annotations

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


def build_tabular_day_matrix(
    prices: np.ndarray,
    timestamps: pd.DatetimeIndex,
    day_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """为第 day_idx 天（24 小时）构建严格因果特征矩阵 X(24, F) 与真实目标 y(24,)。

    仅使用 day_idx 之前已完整结束的日期（t <= day_idx*24 - 1）之历史电价！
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

    ts0 = timestamps[d_start]
    dow = int(ts0.dayofweek)
    doy = int(ts0.dayofyear)
    dow_oh = [1.0 if i == dow else 0.0 for i in range(7)]
    yr_sin = float(np.sin(2.0 * np.pi * doy / 365.25))
    yr_cos = float(np.cos(2.0 * np.pi * doy / 365.25))

    rows = []
    for h in range(24):
        h_prev = (h - 1) % 24
        h_next = (h + 1) % 24
        hr_sin = float(np.sin(2.0 * np.pi * h / 24.0))
        hr_cos = float(np.cos(2.0 * np.pi * h / 24.0))
        feat = [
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
        ]
        rows.append(feat)
    return np.asarray(rows, dtype=float), y


def prebuild_all_days(prices: np.ndarray, timestamps: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """预构造从第 7 天到末尾每日的特征 (N_days, 24, F) 与目标 (N_days, 24)。"""
    n_days = len(prices) // 24
    X_days = []
    y_days = []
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
        dow = int(timestamps[s].dayofweek)
        if dow in (0, 5, 6):  # 周一/周六/周日取 7 天前同小时
            preds.append(prices[s - 168 : s - 144])
        else:  # 周二到周五取 1 天前同小时
            preds.append(prices[s - 24 : s])
    dt = time.perf_counter() - t0
    return np.concatenate(preds).astype(float), float(dt)


def predict_lear_ridge(
    X_days: np.ndarray,
    y_days: np.ndarray,
    eval_start_day: int,
    n_eval_days: int,
    retrain_every: int = 14,
    train_window_days: int = 358,
) -> tuple[np.ndarray, float]:
    """24 小时独立 RidgeCV，仅用过去 358 天有效日窗口，每 14 天重训。"""
    t0 = time.perf_counter()
    preds = np.zeros((n_eval_days, 24), dtype=float)
    models = None
    # 剔除小时专有 3 个尾部维度给单小时模型，或直接保留全部固定常数也无害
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

    dt = time.perf_counter() - t0
    return preds.reshape(-1), float(dt)


def predict_lightgbm(
    X_days: np.ndarray,
    y_days: np.ndarray,
    eval_start_day: int,
    n_eval_days: int,
    retrain_every: int = 14,
    train_window_days: int = 358,
) -> tuple[np.ndarray, float]:
    """统一全局 LightGBM（n_jobs=4 限核，带 hour 与周期特征），每 14 天滚动重训。"""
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

    dt = time.perf_counter() - t0
    return preds.reshape(-1), float(dt)


def predict_chronos_bolt(
    model_id: str,
    prices: np.ndarray,
    eval_start_day: int,
    n_eval_days: int,
    context_len: int = 512,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """在 RTX 5060 GPU 上对 365 天执行离线零样本批量推理（返回 q10, q50, q90, runtime_sec）。"""
    pipe = BaseChronosPipeline.from_pretrained(
        model_id,
        device_map="cuda",
        dtype=torch.float32,
    )
    # 轻量 warm-up
    warm_ctx = torch.tensor(prices[eval_start_day * 24 - context_len : eval_start_day * 24], dtype=torch.float32)
    with torch.no_grad():
        pipe.predict_quantiles(inputs=[warm_ctx], prediction_length=24, quantile_levels=[0.1, 0.5, 0.9])
    torch.cuda.synchronize()

    contexts = [
        torch.tensor(prices[(eval_start_day + i) * 24 - context_len : (eval_start_day + i) * 24], dtype=torch.float32)
        for i in range(n_eval_days)
    ]

    t0 = time.perf_counter()
    q10_all, q50_all, q90_all = [], [], []
    with torch.no_grad():
        for start in range(0, n_eval_days, batch_size):
            batch = contexts[start : start + batch_size]
            q, _ = pipe.predict_quantiles(
                inputs=batch,
                prediction_length=24,
                quantile_levels=[0.1, 0.5, 0.9],
            )
            q_np = q.detach().cpu().numpy()  # (B, 24, 3)
            q10_all.append(q_np[:, :, 0])
            q50_all.append(q_np[:, :, 1])
            q90_all.append(q_np[:, :, 2])
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    del pipe
    torch.cuda.empty_cache()

    q10 = np.concatenate(q10_all, axis=0).reshape(-1).astype(float)
    q50 = np.concatenate(q50_all, axis=0).reshape(-1).astype(float)
    q90 = np.concatenate(q90_all, axis=0).reshape(-1).astype(float)
    return q10, q50, q90, float(dt)


def forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """计算标准电价预测精度及极端区间命中率。"""
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    smape = float(100.0 * np.mean(2.0 * np.abs(err) / (np.abs(y_pred) + np.abs(y_true) + 1e-6)))

    # 负电价识别 F1 (< 0)
    t_neg = y_true < 0.0
    p_neg = y_pred < 0.0
    tp_n = int(np.sum(t_neg & p_neg))
    fp_n = int(np.sum((~t_neg) & p_neg))
    fn_n = int(np.sum(t_neg & (~p_neg)))
    denom = 2 * tp_n + fp_n + fn_n
    neg_f1 = float(100.0 * (2 * tp_n / denom)) if denom > 0 else 0.0

    # >300 尖峰召回率（以及 >200 辅助参考）
    t_spk300 = y_true > 300.0
    n_spk300 = int(np.sum(t_spk300))
    if n_spk300 > 0:
        spk300_rec = float(100.0 * np.sum(t_spk300 & (y_pred > 300.0)) / n_spk300)
    else:
        spk300_rec = None

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "smape_pct": round(smape, 2),
        "neg_price_f1_pct": round(neg_f1, 2),
        "n_spikes_gt300": n_spk300,
        "spike_recall_gt300_pct": round(spk300_rec, 2) if spk300_rec is not None else None,
    }


def run_market(market_key: str, csv_path: Path, params: BessParams) -> dict:
    print(f"\n====================================================")
    print(f"运行市场横评: {market_key} ({csv_path.name})")
    print(f"====================================================")

    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    prices = df["price"].to_numpy(dtype=float)
    timestamps = pd.DatetimeIndex(df["timestamp"])

    # 2025-01-01 00:00 对应行号（2024 闰年 = 366 * 24 = 8784）
    eval_mask = timestamps >= pd.Timestamp("2025-01-01 00:00:00")
    eval_start_idx = int(np.argmax(eval_mask))
    assert eval_start_idx == 8784, f"Expected 8784, got {eval_start_idx}"
    eval_start_day = eval_start_idx // 24
    n_eval_hours = len(prices) - eval_start_idx
    assert n_eval_hours == 8760
    n_eval_days = n_eval_hours // 24  # 365
    y_true = prices[eval_start_idx:]

    print("  1) 构造滞后因果特征表...")
    X_days, y_days = prebuild_all_days(prices, timestamps)

    forecasts: dict[str, dict] = {}
    forecasts["Perfect-Oracle"] = {"pred": y_true.copy(), "time_sec": 0.0}

    print("  2) 推理 Seasonal-Naive...")
    p_sn, t_sn = predict_seasonal_naive(prices, timestamps, eval_start_day, n_eval_days)
    forecasts["Seasonal-Naive"] = {"pred": p_sn, "time_sec": t_sn}

    print("  3) 推理 LEAR-Ridge (358天滑动窗口/14天重训)...")
    p_lear, t_lear = predict_lear_ridge(X_days, y_days, eval_start_day, n_eval_days)
    forecasts["LEAR-Ridge"] = {"pred": p_lear, "time_sec": t_lear}

    print("  4) 推理 LightGBM (n_jobs=4, 14天滚动重训)...")
    p_lgb, t_lgb = predict_lightgbm(X_days, y_days, eval_start_day, n_eval_days)
    forecasts["LightGBM"] = {"pred": p_lgb, "time_sec": t_lgb}

    print("  5) GPU 推理 amazon/chronos-bolt-tiny...")
    q10_t, q50_t, q90_t, t_ct = predict_chronos_bolt("amazon/chronos-bolt-tiny", prices, eval_start_day, n_eval_days)
    forecasts["Chronos-Bolt-Tiny"] = {"pred": q50_t, "q10": q10_t, "q90": q90_t, "time_sec": t_ct}

    print("  6) GPU 推理 amazon/chronos-bolt-mini...")
    q10_m, q50_m, q90_m, t_cm = predict_chronos_bolt("amazon/chronos-bolt-mini", prices, eval_start_day, n_eval_days)
    forecasts["Chronos-Bolt-Mini"] = {"pred": q50_m, "q10": q10_m, "q90": q90_m, "time_sec": t_cm}

    # 先求 Perfect-Oracle 在三种调度模式下的真实净利，取全局物理天花板作对比基准
    oracle_runs = {}
    for mode in ("naive", "linear_deg", "risk_aware"):
        met, pc, pd_out, soc = simulate_forecast_schedule(
            y_true, y_true, prices, eval_start_idx, params, mode=mode
        )
        oracle_runs[mode] = (met, pc, pd_out, soc)

    oracle_best_net = max(oracle_runs[m][0]["true_net_profit"] for m in oracle_runs)
    print(f"  [参考上限] Perfect-Oracle 各模式真实净利: " + ", ".join(
        f"{m}={oracle_runs[m][0]['true_net_profit']:.1f}" for m in ("naive", "linear_deg", "risk_aware")
    ))

    records = []
    traj_store: dict[str, np.ndarray] = {
        "timestamps": timestamps[eval_start_idx:].astype(str).to_numpy(),
        "real_price": y_true,
    }

    for model_name, info in forecasts.items():
        pred = info["pred"]
        f_met = forecast_metrics(y_true, pred)
        traj_store[f"{model_name}__pred"] = pred
        if "q10" in info:
            traj_store[f"{model_name}__q10"] = info["q10"]
            traj_store[f"{model_name}__q90"] = info["q90"]

        for mode in ("naive", "linear_deg", "risk_aware"):
            if model_name == "Perfect-Oracle":
                e_met, pc, pd_out, soc = oracle_runs[mode]
            else:
                e_met, pc, pd_out, soc = simulate_forecast_schedule(
                    pred, y_true, prices, eval_start_idx, params, mode=mode
                )

            cap_vs_best = (
                round(100.0 * e_met["true_net_profit"] / oracle_best_net, 2)
                if abs(oracle_best_net) > 1e-6
                else None
            )
            row = {
                "market": market_key,
                "currency": params.currency,
                "model": model_name,
                "dispatch_mode": mode,
                "infer_time_sec": round(info["time_sec"], 3),
                **f_met,
                "gross_profit": e_met["gross_profit"],
                "cyclic_aging_cost": e_met["cyclic_aging_cost"],
                "calendar_aging_cost": e_met["calendar_aging_cost"],
                "true_net_profit": e_met["true_net_profit"],
                "total_soh_fade_pct": e_met["total_soh_fade_pct"],
                "efc": e_met["efc"],
                "high_soc_pct": e_met["high_soc_pct"],
                "loss_days_pct": e_met["loss_days_pct"],
                "max_drawdown": e_met["max_drawdown"],
                "capture_vs_oracle_best_pct": cap_vs_best,
            }
            records.append(row)
            traj_store[f"{model_name}__{mode}__soc"] = soc
            traj_store[f"{model_name}__{mode}__daily_net"] = e_met["daily_net"]

    # 第 7 位选手：免预测自适应门槛
    print("  7) 模拟免预测自适应策略 No-Forecast-Adaptive...")
    t0 = time.perf_counter()
    nf_met, nf_pc, nf_pd, nf_soc = simulate_no_forecast_adaptive(y_true, prices, eval_start_idx, params)
    nf_time = time.perf_counter() - t0
    cap_nf = round(100.0 * nf_met["true_net_profit"] / oracle_best_net, 2) if abs(oracle_best_net) > 1e-6 else None
    records.append(
        {
            "market": market_key,
            "currency": params.currency,
            "model": "No-Forecast-Adaptive",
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
            "calendar_aging_cost": nf_met["calendar_aging_cost"],
            "true_net_profit": nf_met["true_net_profit"],
            "total_soh_fade_pct": nf_met["total_soh_fade_pct"],
            "efc": nf_met["efc"],
            "high_soc_pct": nf_met["high_soc_pct"],
            "loss_days_pct": nf_met["loss_days_pct"],
            "max_drawdown": nf_met["max_drawdown"],
            "capture_vs_oracle_best_pct": cap_nf,
        }
    )
    traj_store["No-Forecast-Adaptive__soc"] = nf_soc
    traj_store["No-Forecast-Adaptive__daily_net"] = nf_met["daily_net"]

    npz_path = RESULTS / f"predictions_{market_key.lower()}.npz"
    np.savez_compressed(npz_path, **traj_store)
    print(f"  Saved trajectories to {npz_path}")

    return {"market": market_key, "oracle_best_net": round(oracle_best_net, 2), "records": records}


def main() -> None:
    sa_res = run_market("AEMO_SA1", PROCESSED / "aemo_sa1_hourly_2024_2025.csv", MARKET_PARAMS["AEMO_SA1"])
    de_res = run_market("DE_LU", PROCESSED / "de_lu_hourly_2024_2025.csv", MARKET_PARAMS["DE_LU"])

    all_records = sa_res["records"] + de_res["records"]
    df_out = pd.DataFrame(all_records)
    csv_path = RESULTS / "milestone1_summary.csv"
    df_out.to_csv(csv_path, index=False)

    summary_json = {
        "eval_period": "2025-01-01 to 2025-12-31 (365 days / 8760 hours)",
        "markets": {
            "AEMO_SA1": {"oracle_best_net": sa_res["oracle_best_net"], "currency": "AUD"},
            "DE_LU": {"oracle_best_net": de_res["oracle_best_net"], "currency": "EUR"},
        },
        "records": all_records,
    }
    json_path = RESULTS / "milestone1_summary.json"
    json_path.write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n==================== 关键结果速览 ====================")
    cols = [
        "market", "model", "dispatch_mode", "mae", "neg_price_f1_pct",
        "gross_profit", "cyclic_aging_cost", "calendar_aging_cost",
        "true_net_profit", "efc", "high_soc_pct",
    ]
    print(df_out[cols].to_string(index=False))
    print(f"\nSaved summary CSV to {csv_path}")
    print(f"Saved summary JSON to {json_path}")


if __name__ == "__main__":
    main()

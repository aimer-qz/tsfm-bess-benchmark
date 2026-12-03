"""Reviewer #2 防御补强实验：
D1) 公平物理感知基线对比 (linear_deg, linear_soc_cap65, xu_pwl_cyc_only, pidd_full)
D2) 独立失配退化账本稳健性检验 (Standard NMC vs LFP_low_soc_sens vs SemiEmp_mid)
D3) M2 4层代理循环成本与真实 ASTM Rainflow 偏差统计 + 7天环状块配对 Bootstrap 95% CI
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "src"))

from bess_physics import (
    MARKET_PARAMS,
    BessParams,
    _init_layer_energies,
    compute_asymmetric_signals,
    evaluate_operation,
    rainflow_cycles,
)

PROCESSED = BENCH_ROOT / "data" / "processed"
RESULTS = BENCH_ROOT / "results"

MARKETS: list[tuple[str, Path]] = [
    ("AEMO_SA1", PROCESSED / "aemo_sa1_hourly_2024_2025.csv"),
    ("AEMO_VIC1", PROCESSED / "aemo_vic1_hourly_2024_2025.csv"),
    ("DE_LU", PROCESSED / "de_lu_hourly_2024_2025.csv"),
    ("NL", PROCESSED / "nl_hourly_2024_2025.csv"),
]

TARGET_MODELS = [
    "Chronos-Bolt-Mini",
    "LightGBM-Quantile",
    "LEAR-Ridge",
    "Perfect-Oracle",
]
DIST_MODELS = {"LightGBM-Quantile", "Chronos-Bolt-Mini"}

_XU_CACHE: dict[tuple, dict] = {}
_PIDD_CACHE: dict[tuple, dict] = {}


def solve_day_xu_pwl_cyc_only(
    price_day: np.ndarray,
    e_init: np.ndarray,
    params: BessParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Xu 2018 4层循环边际成本模型（无日历惩罚、无终端残值），使用点预测。"""
    p_c = np.asarray(price_day, dtype=float)
    p_d = p_c
    H = len(p_c)
    K = 4
    c_lin = params.linear_deg_cost_per_mwh
    e_seg_max = (params.soc_max - params.soc_min) * params.e_nom_mwh / K
    layer_pen = np.array([(2 * k + 1) / K * c_lin for k in range(K)], dtype=float)

    n_c = K * H
    off_d = n_c
    off_u = 2 * n_c
    n_vars = off_u + H

    c_obj = np.zeros(n_vars, dtype=float)
    for k in range(K):
        s_c = k * H
        s_d = off_d + k * H
        c_obj[s_c : s_c + H] = (p_c + layer_pen[k]) * params.dt_h
        c_obj[s_d : s_d + H] = (-p_d + layer_pen[k]) * params.dt_h

    cache_key = (
        H, K, params.p_max_mw, params.e_nom_mwh,
        params.dt_h, params.eta_c, params.eta_d, params.soc_min, params.soc_max,
    )
    tpl = _XU_CACHE.get(cache_key)
    if tpl is None:
        lb = np.zeros(n_vars, dtype=float)
        ub = np.full(n_vars, params.p_max_mw, dtype=float)
        ub[off_u : off_u + H] = 1.0
        bounds = Bounds(lb=lb, ub=ub)

        integ = np.zeros(n_vars, dtype=int)
        integ[off_u : off_u + H] = 1

        rows, rlb, rub = [], [], []
        for k in range(K):
            for t in range(H):
                row = np.zeros(n_vars, dtype=float)
                row[k * H : k * H + t + 1] = params.eta_c * params.dt_h
                row[off_d + k * H : off_d + k * H + t + 1] = -params.dt_h / params.eta_d
                rows.append(row)
                rlb.append(0.0)
                rub.append(e_seg_max)

        for t in range(H):
            rc = np.zeros(n_vars, dtype=float)
            rd = np.zeros(n_vars, dtype=float)
            for k in range(K):
                rc[k * H + t] = 1.0
                rd[off_d + k * H + t] = 1.0
            rc[off_u + t] = -params.p_max_mw
            rd[off_u + t] = params.p_max_mw
            rows.append(rc)
            rlb.append(-np.inf)
            rub.append(0.0)
            rows.append(rd)
            rlb.append(-np.inf)
            rub.append(params.p_max_mw)

        tpl = {
            "A": sparse.csc_matrix(np.vstack(rows)),
            "base_lb": np.asarray(rlb, dtype=float),
            "base_ub": np.asarray(rub, dtype=float),
            "bounds": bounds,
            "integrality": integ,
        }
        _XU_CACHE[cache_key] = tpl

    c_lb = tpl["base_lb"].copy()
    c_ub = tpl["base_ub"].copy()
    for k in range(K):
        c_lb[k * H : (k + 1) * H] -= e_init[k]
        c_ub[k * H : (k + 1) * H] -= e_init[k]

    res = milp(
        c=c_obj,
        integrality=tpl["integrality"],
        bounds=tpl["bounds"],
        constraints=LinearConstraint(tpl["A"], c_lb, c_ub),
    )

    if not res.success:
        p_chg = np.zeros(H, dtype=float)
        p_dis = np.zeros(H, dtype=float)
        e_end = e_init.copy()
        surrogate_cyc = 0.0
    else:
        x = res.x
        u_bin = x[off_u : off_u + H] > 0.5
        c_k = np.maximum(0.0, x[:n_c].reshape(K, H)) * u_bin[None, :]
        d_k = np.maximum(0.0, x[off_d : off_d + n_c].reshape(K, H)) * (~u_bin)[None, :]
        p_chg = np.clip(np.sum(c_k, axis=0), 0.0, params.p_max_mw)
        p_dis = np.clip(np.sum(d_k, axis=0), 0.0, params.p_max_mw)
        e_end = np.clip(
            e_init + np.sum(c_k * params.eta_c - d_k / params.eta_d, axis=1) * params.dt_h,
            0.0,
            e_seg_max,
        )
        surrogate_cyc = float(np.sum(layer_pen[:, None] * (c_k + d_k) * params.dt_h))

    soc_day = np.empty(H + 1, dtype=float)
    soc_day[0] = params.soc_min + float(np.sum(e_init)) / params.e_nom_mwh
    for t in range(H):
        soc_next = soc_day[t] + (p_chg[t] * params.eta_c - p_dis[t] / params.eta_d) * params.dt_h / params.e_nom_mwh
        soc_day[t + 1] = float(np.clip(soc_next, params.soc_min, params.soc_max))
    return p_chg, p_dis, soc_day[1:], e_end, surrogate_cyc


def solve_day_stacked_with_surrogate(
    price_chg: np.ndarray,
    price_dis: np.ndarray,
    e_init: np.ndarray,
    params: BessParams,
    mode: str,
    hist_7d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """与 bess_physics.solve_day_milp_stacked 完全等价，额外返回优化器内部循环代理成本。"""
    from bess_physics import _cal_piecewise_slopes

    p_c = np.asarray(price_chg, dtype=float)
    p_d = np.asarray(price_dis, dtype=float)
    H = len(p_c)
    c_lin = params.linear_deg_cost_per_mwh

    use_cal_m1 = mode in ("pidd_m1", "pidd_m12", "pidd_full")
    use_stack_m2 = mode in ("pidd_m12", "pidd_full")
    K = 4 if use_stack_m2 else 1

    e_seg_max = (params.soc_max - params.soc_min) * params.e_nom_mwh / K
    if mode in ("linear_deg", "pidd_m1"):
        layer_pen = np.array([c_lin], dtype=float)
    elif mode in ("pidd_m12", "pidd_full"):
        layer_pen = np.array([(2 * k + 1) / K * c_lin for k in range(K)], dtype=float)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    n_cal_segs = 8 if use_cal_m1 else 0
    seg_w, cal_slopes = _cal_piecewise_slopes(params, n_segs=8) if use_cal_m1 else (0.0, np.zeros(0))

    n_c = K * H
    off_d = n_c
    off_u = 2 * n_c
    off_cal = off_u + H
    n_vars = off_cal + n_cal_segs * H

    c_obj = np.zeros(n_vars, dtype=float)
    v_term = 0.0
    if use_cal_m1 and hist_7d is not None and len(hist_7d) >= 24:
        p35_7d = float(np.percentile(hist_7d, 35))
        mean_7d = float(np.mean(hist_7d))
        if use_stack_m2:
            v_raw = max(0.0, p35_7d) - 0.5 * c_lin
            v_term = max(0.0, min(v_raw, max(0.0, mean_7d)))
        else:
            v_raw = max(0.0, p35_7d) - c_lin
            v_term = max(0.0, min(v_raw, max(0.0, mean_7d)))

    for k in range(K):
        s_c = k * H
        s_d = off_d + k * H
        c_obj[s_c : s_c + H] = (p_c + layer_pen[k]) * params.dt_h
        c_obj[s_d : s_d + H] = (-p_d + layer_pen[k]) * params.dt_h
        if v_term > 0.0:
            vt_k = max(0.0, v_term - layer_pen[k]) if use_stack_m2 else v_term
            if vt_k > 0.0:
                c_obj[s_c : s_c + H] -= vt_k * params.eta_c * params.eta_d * params.dt_h
                c_obj[s_d : s_d + H] += vt_k * params.dt_h

    if use_cal_m1:
        for m in range(n_cal_segs):
            s_m = off_cal + m * H
            c_obj[s_m : s_m + H] = cal_slopes[m]

    cache_key = (
        H, K, use_cal_m1, params.p_max_mw, params.e_nom_mwh,
        params.dt_h, params.eta_c, params.eta_d, params.soc_min, params.soc_max,
    )
    tpl = _PIDD_CACHE.get(cache_key)
    if tpl is None:
        lb = np.zeros(n_vars, dtype=float)
        ub = np.full(n_vars, params.p_max_mw, dtype=float)
        ub[off_u : off_u + H] = 1.0
        if use_cal_m1:
            ub[off_cal:] = seg_w
        bounds = Bounds(lb=lb, ub=ub)

        integ = np.zeros(n_vars, dtype=int)
        integ[off_u : off_u + H] = 1

        rows, rlb, rub = [], [], []
        for k in range(K):
            for t in range(H):
                row = np.zeros(n_vars, dtype=float)
                row[k * H : k * H + t + 1] = params.eta_c * params.dt_h
                row[off_d + k * H : off_d + k * H + t + 1] = -params.dt_h / params.eta_d
                rows.append(row)
                rlb.append(0.0)
                rub.append(e_seg_max)

        for t in range(H):
            rc = np.zeros(n_vars, dtype=float)
            rd = np.zeros(n_vars, dtype=float)
            for k in range(K):
                rc[k * H + t] = 1.0
                rd[off_d + k * H + t] = 1.0
            rc[off_u + t] = -params.p_max_mw
            rd[off_u + t] = params.p_max_mw
            rows.append(rc)
            rlb.append(-np.inf)
            rub.append(0.0)
            rows.append(rd)
            rlb.append(-np.inf)
            rub.append(params.p_max_mw)

        if use_cal_m1:
            for t in range(H):
                rm = np.zeros(n_vars, dtype=float)
                for k in range(K):
                    if t > 0:
                        rm[k * H : k * H + t] = (params.eta_c * params.dt_h) / params.e_nom_mwh
                        rm[off_d + k * H : off_d + k * H + t] = -(params.dt_h / params.eta_d) / params.e_nom_mwh
                    rm[k * H + t] = 0.5 * (params.eta_c * params.dt_h) / params.e_nom_mwh
                    rm[off_d + k * H + t] = -0.5 * (params.dt_h / params.eta_d) / params.e_nom_mwh
                for m in range(n_cal_segs):
                    rm[off_cal + m * H + t] = -1.0
                rows.append(rm)
                rlb.append(0.0)
                rub.append(0.0)

        tpl = {
            "A": sparse.csc_matrix(np.vstack(rows)),
            "base_lb": np.asarray(rlb, dtype=float),
            "base_ub": np.asarray(rub, dtype=float),
            "bounds": bounds,
            "integrality": integ,
        }
        _PIDD_CACHE[cache_key] = tpl

    c_lb = tpl["base_lb"].copy()
    c_ub = tpl["base_ub"].copy()
    for k in range(K):
        c_lb[k * H : (k + 1) * H] -= e_init[k]
        c_ub[k * H : (k + 1) * H] -= e_init[k]
    if use_cal_m1:
        off_cal_r = K * H + 2 * H
        e_tot_soc = float(np.sum(e_init)) / params.e_nom_mwh
        c_lb[off_cal_r:] -= e_tot_soc
        c_ub[off_cal_r:] -= e_tot_soc

    res = milp(
        c=c_obj,
        integrality=tpl["integrality"],
        bounds=tpl["bounds"],
        constraints=LinearConstraint(tpl["A"], c_lb, c_ub),
    )

    if not res.success:
        p_chg = np.zeros(H, dtype=float)
        p_dis = np.zeros(H, dtype=float)
        e_end = e_init.copy()
        surrogate_cyc = 0.0
    else:
        x = res.x
        u_bin = x[off_u : off_u + H] > 0.5
        c_k = np.maximum(0.0, x[:n_c].reshape(K, H)) * u_bin[None, :]
        d_k = np.maximum(0.0, x[off_d : off_d + n_c].reshape(K, H)) * (~u_bin)[None, :]
        p_chg = np.clip(np.sum(c_k, axis=0), 0.0, params.p_max_mw)
        p_dis = np.clip(np.sum(d_k, axis=0), 0.0, params.p_max_mw)
        e_end = np.clip(
            e_init + np.sum(c_k * params.eta_c - d_k / params.eta_d, axis=1) * params.dt_h,
            0.0,
            e_seg_max,
        )
        surrogate_cyc = float(np.sum(layer_pen[:, None] * (c_k + d_k) * params.dt_h))

    soc_day = np.empty(H + 1, dtype=float)
    soc_day[0] = params.soc_min + float(np.sum(e_init)) / params.e_nom_mwh
    for t in range(H):
        soc_next = soc_day[t] + (p_chg[t] * params.eta_c - p_dis[t] / params.eta_d) * params.dt_h / params.e_nom_mwh
        soc_day[t + 1] = float(np.clip(soc_next, params.soc_min, params.soc_max))
    return p_chg, p_dis, soc_day[1:], e_end, surrogate_cyc


def simulate_strategy(
    strategy: str,
    pred_prices: np.ndarray,
    real_prices: np.ndarray,
    hist_all_prices: np.ndarray,
    eval_start_idx: int,
    std_params: BessParams,
    dist_info: dict[str, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """运行一年（365天）特定调度策略，返回 (p_chg, p_dis, soc_traj, surrogate_daily_cyc)。"""
    n_hours = len(real_prices)
    n_days = n_hours // 24

    if strategy == "linear_soc_cap65":
        opt_params = replace(std_params, soc_max=0.65)
        n_layers = 1
    elif strategy == "linear_deg":
        opt_params = std_params
        n_layers = 1
    elif strategy in ("xu_pwl_cyc_only", "pidd_full"):
        opt_params = std_params
        n_layers = 4
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    e_cur = _init_layer_energies(opt_params.soc_init, opt_params, n_layers)
    p_chg_all = np.zeros(n_hours, dtype=float)
    p_dis_all = np.zeros(n_hours, dtype=float)
    soc_traj = np.empty(n_hours + 1, dtype=float)
    soc_traj[0] = opt_params.soc_init
    surrogate_daily = np.zeros(n_days, dtype=float)

    for d in range(n_days):
        s = d * 24
        e = s + 24
        global_s = eval_start_idx + s
        hist_30d = hist_all_prices[max(0, global_s - 720) : global_s]
        hist_7d = hist_all_prices[max(0, global_s - 168) : global_s]
        day_dist = {k: v[s:e] for k, v in dist_info.items()} if dist_info is not None else None

        if strategy == "xu_pwl_cyc_only":
            pc, pd_out, soc_next, e_cur, sur_cyc = solve_day_xu_pwl_cyc_only(
                pred_prices[s:e], e_cur, opt_params
            )
        elif strategy in ("linear_deg", "linear_soc_cap65"):
            pc, pd_out, soc_next, e_cur, sur_cyc = solve_day_stacked_with_surrogate(
                pred_prices[s:e], pred_prices[s:e], e_cur, opt_params, mode="linear_deg", hist_7d=None
            )
        else:
            p_c_sig, p_d_sig = compute_asymmetric_signals(
                point_pred=pred_prices[s:e],
                dist_info=day_dist,
                use_m3=True,
                hist_30d=hist_30d,
                use_soft_clip=True,
            )
            pc, pd_out, soc_next, e_cur, sur_cyc = solve_day_stacked_with_surrogate(
                p_c_sig, p_d_sig, e_cur, opt_params, mode="pidd_full", hist_7d=hist_7d
            )

        p_chg_all[s:e] = pc
        p_dis_all[s:e] = pd_out
        soc_traj[s + 1 : e + 1] = soc_next
        surrogate_daily[d] = sur_cyc

    return p_chg_all, p_dis_all, soc_traj, surrogate_daily


def paired_block_bootstrap(
    daily_a: np.ndarray,
    daily_b: np.ndarray,
    block_len: int = 7,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """对每日收益序列 A - B 执行 7 天环状块配对 Bootstrap。"""
    diff = np.asarray(daily_a, dtype=float) - np.asarray(daily_b, dtype=float)
    n = len(diff)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    idx = idx.reshape(n_boot, n_blocks * block_len)[:, :n]
    boot_totals = np.sum(diff[idx], axis=1)

    p_le0 = float(np.mean(boot_totals <= 0.0))
    p_ge0 = float(np.mean(boot_totals >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le0, p_ge0))

    return {
        "observed_annual_diff": round(float(np.sum(diff)), 2),
        "boot_mean": round(float(np.mean(boot_totals)), 2),
        "ci95_low": round(float(np.percentile(boot_totals, 2.5)), 2),
        "ci95_high": round(float(np.percentile(boot_totals, 97.5)), 2),
        "p_value_two_sided": round(p_two, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    d1_rows: list[dict] = []
    d2_rows: list[dict] = []
    d3_surrogate_rows: list[dict] = []
    d3_paired_ci_rows: list[dict] = []

    for market_key, csv_path in MARKETS:
        print(f"\n=== Processing {market_key} ===", flush=True)
        std_params = MARKET_PARAMS[market_key]
        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        prices = df["price"].to_numpy(dtype=float)
        timestamps = pd.DatetimeIndex(df["timestamp"])
        eval_start_idx = int(np.argmax(timestamps >= pd.Timestamp("2025-01-01 00:00:00")))
        y_true = prices[eval_start_idx:]

        npz_path = RESULTS / f"m2_predictions_{market_key.lower()}.npz"
        with np.load(npz_path, allow_pickle=True) as npz:
            # D1 & D2 across 4 target models x 4 strategies
            ledger_defs = {
                "Standard_NMC": std_params,
                "LFP_low_soc_sens": replace(
                    std_params,
                    cal_base_annual=0.010,
                    cal_soc_beta=0.6,
                    cycles_at_80dod=6000.0,
                    dod_exponent=1.5,
                ),
                "SemiEmp_mid": replace(
                    std_params,
                    cal_base_annual=0.012,
                    cal_soc_beta=1.2,
                    cycles_at_80dod=5000.0,
                    dod_exponent=1.7,
                ),
            }

            for model_name in TARGET_MODELS:
                pred = npz[f"{model_name}__pred"].astype(float)
                dist_info = None
                if model_name in DIST_MODELS:
                    dist_info = {
                        "q10": npz[f"{model_name}__q10"].astype(float),
                        "q50": pred,
                        "q90": npz[f"{model_name}__q90"].astype(float),
                        "p_exp": npz[f"{model_name}__p_exp"].astype(float),
                    }

                for strat in ("linear_deg", "linear_soc_cap65", "xu_pwl_cyc_only", "pidd_full"):
                    pc, pd_out, soc_traj, sur_daily = simulate_strategy(
                        strategy=strat,
                        pred_prices=pred,
                        real_prices=y_true,
                        hist_all_prices=prices,
                        eval_start_idx=eval_start_idx,
                        std_params=std_params,
                        dist_info=dist_info,
                    )

                    # Evaluate under Standard_NMC (D1) and mismatched ledgers (D2)
                    std_m = evaluate_operation(y_true, pc, pd_out, soc_traj, ledger_defs["Standard_NMC"])
                    d1_rows.append({
                        "market": market_key,
                        "currency": std_params.currency,
                        "model": model_name,
                        "strategy": strat,
                        "true_net_profit": std_m["true_net_profit"],
                        "gross_profit": std_m["gross_profit"],
                        "cyclic_aging_cost": std_m["cyclic_aging_cost"],
                        "calendar_aging_cost": std_m["calendar_aging_cost"],
                        "min_possible_cal_cost": std_m["min_possible_cal_cost"],
                        "excess_cal_cost": std_m["excess_cal_cost"],
                        "efc": std_m["efc"],
                        "high_soc_pct": std_m["high_soc_pct"],
                        "neg_price_charge_mwh": std_m["neg_price_charge_mwh"],
                        "total_soh_fade_pct": std_m["total_soh_fade_pct"],
                    })

                    for l_name, l_params in ledger_defs.items():
                        lm = std_m if l_name == "Standard_NMC" else evaluate_operation(
                            y_true, pc, pd_out, soc_traj, l_params
                        )
                        d2_rows.append({
                            "market": market_key,
                            "currency": std_params.currency,
                            "ledger": l_name,
                            "model": model_name,
                            "strategy": strat,
                            "true_net_profit": lm["true_net_profit"],
                            "cyclic_aging_cost": lm["cyclic_aging_cost"],
                            "calendar_aging_cost": lm["calendar_aging_cost"],
                            "total_soh_fade_pct": lm["total_soh_fade_pct"],
                        })

                    # D3 surrogate vs ASTM Rainflow error on pidd_full for Chronos-Bolt-Mini & Perfect-Oracle
                    if strat == "pidd_full" and model_name in ("Chronos-Bolt-Mini", "Perfect-Oracle"):
                        n_days = len(sur_daily)
                        rf_daily = np.zeros(n_days, dtype=float)
                        for d in range(n_days):
                            soc_d = soc_traj[d * 24 : d * 24 + 25]
                            cyc_d = rainflow_cycles(soc_d)
                            delta_d = sum(w * std_params.k_cyc * (dod ** std_params.dod_exponent) for dod, w in cyc_d)
                            rf_daily[d] = (delta_d / std_params.eol_fade) * std_params.c_rep

                        sur_sum = float(np.sum(sur_daily))
                        rf_sum_daily = float(np.sum(rf_daily))
                        rf_annual = float(std_m["cyclic_aging_cost"])
                        day_diff = sur_daily - rf_daily
                        active_mask = (sur_daily > 1e-6) | (rf_daily > 1e-6)
                        rel_day_pct = np.where(
                            rf_daily > 1.0, 100.0 * (sur_daily - rf_daily) / rf_daily, np.nan
                        )
                        valid_rel = rel_day_pct[np.isfinite(rel_day_pct)]

                        d3_surrogate_rows.append({
                            "market": market_key,
                            "currency": std_params.currency,
                            "model": model_name,
                            "surrogate_annual_sum": round(sur_sum, 2),
                            "rainflow_annual_total": round(rf_annual, 2),
                            "rainflow_daily_sum": round(rf_sum_daily, 2),
                            "annual_abs_diff_vs_total": round(sur_sum - rf_annual, 2),
                            "annual_rel_diff_vs_total_pct": round(100.0 * (sur_sum - rf_annual) / max(1e-6, rf_annual), 2),
                            "daily_active_days": int(np.sum(active_mask)),
                            "daily_diff_p50": round(float(np.percentile(day_diff, 50)), 2),
                            "daily_diff_p90": round(float(np.percentile(day_diff, 90)), 2),
                            "daily_diff_p95": round(float(np.percentile(day_diff, 95)), 2),
                            "daily_abs_diff_p50": round(float(np.percentile(np.abs(day_diff), 50)), 2),
                            "daily_abs_diff_p95": round(float(np.percentile(np.abs(day_diff), 95)), 2),
                            "daily_rel_err_p50_pct": round(float(np.percentile(valid_rel, 50)), 2) if len(valid_rel) else 0.0,
                            "daily_rel_err_p95_pct": round(float(np.percentile(valid_rel, 95)), 2) if len(valid_rel) else 0.0,
                        })

            # D3 Paired 7-day circular block bootstrap CIs using cached daily_net arrays
            pair_specs = [
                ("PIDD_vs_Linear__Chronos-Bolt-Mini", "Chronos-Bolt-Mini__pidd_full__daily_net", "Chronos-Bolt-Mini__linear_deg__daily_net"),
                ("PIDD_vs_Linear__LightGBM-Quantile", "LightGBM-Quantile__pidd_full__daily_net", "LightGBM-Quantile__linear_deg__daily_net"),
                ("PIDD_vs_Linear__LEAR-Ridge", "LEAR-Ridge__pidd_full__daily_net", "LEAR-Ridge__linear_deg__daily_net"),
                ("LEAR-Ridge_vs_Chronos-Bolt-Mini__PIDD", "LEAR-Ridge__pidd_full__daily_net", "Chronos-Bolt-Mini__pidd_full__daily_net"),
                ("Chronos-Bolt-Tiny_vs_Small__PIDD", "Chronos-Bolt-Tiny__pidd_full__daily_net", "Chronos-Bolt-Small__pidd_full__daily_net"),
                ("LightGBM-Quantile_vs_Chronos-Bolt-Mini__PIDD", "LightGBM-Quantile__pidd_full__daily_net", "Chronos-Bolt-Mini__pidd_full__daily_net"),
            ]
            for label, key_a, key_b in pair_specs:
                res_ci = paired_block_bootstrap(npz[key_a], npz[key_b], block_len=7, n_boot=5000, seed=42)
                d3_paired_ci_rows.append({
                    "market": market_key,
                    "currency": std_params.currency,
                    "comparison": label,
                    **res_ci,
                })

    summary = {
        "elapsed_sec": round(float(time.perf_counter() - t0), 2),
        "d1_fair_baselines": d1_rows,
        "d2_mismatch_ledgers": d2_rows,
        "d3_surrogate_vs_rainflow": d3_surrogate_rows,
        "d3_paired_block_bootstrap_ci": d3_paired_ci_rows,
    }
    out_path = RESULTS / "v2_defense_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {out_path} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

"""v4 对称补强与统计检验脚本：
1. 对称化学基线 (Linear_match & Xu4_match vs PIDD_match) @ SemiEmp_mid & LFP_low_soc_sens
2. Linear-Deg + V_term 剥离实验 (拆出 V_term 单独贡献 vs M1 凸日历惩罚贡献)
3. PIDD v2 vs Xu 4-Layer 7天块配对 Bootstrap 95% CI + SA1 MAE 差异 Diebold-Mariano (HAC lag=24) 检验
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.stats import t as student_t

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "src"))

from bess_physics import MARKET_PARAMS, BessParams, evaluate_operation, simulate_forecast_schedule
from run_reviewer_defense_exps import (
    paired_block_bootstrap,
    simulate_strategy,
    solve_day_xu_pwl_cyc_only,
)

PROCESSED = BENCH_ROOT / "data" / "processed"
RESULTS = BENCH_ROOT / "results"

MARKETS: list[tuple[str, Path]] = [
    ("AEMO_SA1", PROCESSED / "aemo_sa1_hourly_2024_2025.csv"),
    ("AEMO_VIC1", PROCESSED / "aemo_vic1_hourly_2024_2025.csv"),
    ("DE_LU", PROCESSED / "de_lu_hourly_2024_2025.csv"),
    ("NL", PROCESSED / "nl_hourly_2024_2025.csv"),
]

_LIN_VT_CACHE: dict[tuple, dict] = {}


def solve_day_linear_vterm(
    price_day: np.ndarray,
    hist_7d: np.ndarray,
    e_init: float,
    params: BessParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """K=1, M=0, c_1=c_lin + 与 PIDD-M1 完全相同的因果 7 天终端估值 V_term。"""
    p = np.asarray(price_day, dtype=float)
    H = len(p)
    c_lin = params.linear_deg_cost_per_mwh
    e_seg_max = (params.soc_max - params.soc_min) * params.e_nom_mwh

    v_term = 0.0
    if hist_7d is not None and len(hist_7d) >= 24:
        p35_7d = float(np.percentile(hist_7d, 35))
        mean_7d = float(np.mean(hist_7d))
        v_raw = max(0.0, p35_7d) - c_lin
        v_term = max(0.0, min(v_raw, max(0.0, mean_7d)))

    n_vars = 3 * H  # p_chg(H), p_dis(H), u(H)
    off_d = H
    off_u = 2 * H
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[:H] = (p + c_lin) * params.dt_h
    c_obj[off_d:off_u] = (-p + c_lin) * params.dt_h
    if v_term > 0.0:
        c_obj[:H] -= v_term * params.eta_c * params.eta_d * params.dt_h
        c_obj[off_d:off_u] += v_term * params.dt_h

    cache_key = (H, params.p_max_mw, params.e_nom_mwh, params.dt_h, params.eta_c, params.eta_d, params.soc_min, params.soc_max)
    tpl = _LIN_VT_CACHE.get(cache_key)
    if tpl is None:
        lb = np.zeros(n_vars, dtype=float)
        ub = np.full(n_vars, params.p_max_mw, dtype=float)
        ub[off_u:] = 1.0
        integ = np.zeros(n_vars, dtype=int)
        integ[off_u:] = 1

        rows, rlb, rub = [], [], []
        for t in range(H):
            row = np.zeros(n_vars, dtype=float)
            row[: t + 1] = params.eta_c * params.dt_h
            row[off_d : off_d + t + 1] = -params.dt_h / params.eta_d
            rows.append(row)
            rlb.append(0.0)
            rub.append(e_seg_max)
        for t in range(H):
            rc = np.zeros(n_vars, dtype=float)
            rd = np.zeros(n_vars, dtype=float)
            rc[t] = 1.0
            rc[off_u + t] = -params.p_max_mw
            rd[off_d + t] = 1.0
            rd[off_u + t] = params.p_max_mw
            rows.append(rc)
            rlb.append(-np.inf)
            rub.append(0.0)
            rows.append(rd)
            rlb.append(-np.inf)
            rub.append(params.p_max_mw)
        tpl = {
            "A": np.vstack(rows),
            "base_lb": np.asarray(rlb, dtype=float),
            "base_ub": np.asarray(rub, dtype=float),
            "bounds": Bounds(lb=lb, ub=ub),
            "integrality": integ,
        }
        _LIN_VT_CACHE[cache_key] = tpl

    c_lb = tpl["base_lb"].copy()
    c_ub = tpl["base_ub"].copy()
    c_lb[:H] -= e_init
    c_ub[:H] -= e_init

    res = milp(c=c_obj, integrality=tpl["integrality"], bounds=tpl["bounds"], constraints=LinearConstraint(tpl["A"], c_lb, c_ub))
    if not res.success:
        pc = np.zeros(H, dtype=float)
        pd_out = np.zeros(H, dtype=float)
        e_end = e_init
    else:
        x = res.x
        u_bin = x[off_u:] > 0.5
        pc = np.clip(np.maximum(0.0, x[:H]) * u_bin, 0.0, params.p_max_mw)
        pd_out = np.clip(np.maximum(0.0, x[off_d:off_u]) * (~u_bin), 0.0, params.p_max_mw)
        e_end = float(np.clip(e_init + np.sum(pc * params.eta_c - pd_out / params.eta_d) * params.dt_h, 0.0, e_seg_max))

    soc_day = np.empty(H + 1, dtype=float)
    soc_day[0] = params.soc_min + e_init / params.e_nom_mwh
    for t in range(H):
        soc_day[t + 1] = float(np.clip(soc_day[t] + (pc[t] * params.eta_c - pd_out[t] / params.eta_d) * params.dt_h / params.e_nom_mwh, params.soc_min, params.soc_max))
    return pc, pd_out, soc_day[1:], e_end


def simulate_xu4_for_params(
    pred_prices: np.ndarray,
    real_prices: np.ndarray,
    params: BessParams,
) -> dict:
    """用给定化学参数 c_params 对 Xu 4-Layer 进行全年 365 天参数匹配运行并审计。"""
    n_hours = len(real_prices)
    n_days = n_hours // 24
    e_seg_max = (params.soc_max - params.soc_min) * params.e_nom_mwh / 4.0
    e_avail = max(0.0, (params.soc_init - params.soc_min) * params.e_nom_mwh)
    e_cur = np.zeros(4, dtype=float)
    rem = e_avail
    for k in range(4):
        tk = min(e_seg_max, max(0.0, rem))
        e_cur[k] = tk
        rem -= tk

    pc_all = np.zeros(n_hours, dtype=float)
    pd_all = np.zeros(n_hours, dtype=float)
    soc_traj = np.empty(n_hours + 1, dtype=float)
    soc_traj[0] = params.soc_init
    for d in range(n_days):
        s, e = d * 24, (d + 1) * 24
        pc, pd_out, soc_next, e_cur, _ = solve_day_xu_pwl_cyc_only(pred_prices[s:e], e_cur, params)
        pc_all[s:e] = pc
        pd_all[s:e] = pd_out
        soc_traj[s + 1 : e + 1] = soc_next
    return evaluate_operation(real_prices, pc_all, pd_all, soc_traj, params)


def dm_test_mae(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, lag: int = 24) -> dict[str, float]:
    """Diebold-Mariano 检验 (基于逐小时绝对误差差值 d = |e_A| - |e_B|, Newey-West Bartlett HAC)."""
    e_a = np.abs(pred_a - y_true)
    e_b = np.abs(pred_b - y_true)
    d = e_a - e_b
    n = len(d)
    d_mean = float(np.mean(d))
    dc = d - d_mean
    gamma0 = float(np.dot(dc, dc) / n)
    var_hac = gamma0
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        gk = float(np.dot(dc[k:], dc[:-k]) / n)
        var_hac += 2.0 * w * gk
    var_hac = max(var_hac, gamma0 * 0.05)
    se = math.sqrt(var_hac / n)
    dm_stat = d_mean / se
    p_val = float(2.0 * student_t.sf(abs(dm_stat), df=n - 1))
    return {
        "mae_a": round(float(np.mean(e_a)), 2),
        "mae_b": round(float(np.mean(e_b)), 2),
        "mean_diff": round(d_mean, 4),
        "hac_se": round(se, 4),
        "dm_stat": round(dm_stat, 3),
        "p_value": round(p_val, 6),
    }


def main() -> None:
    t0 = time.perf_counter()
    v2_def = json.loads((RESULTS / "v2_defense_summary.json").read_text(encoding="utf-8"))
    d2m = {(r["ledger"], r["market"]): r for r in v2_def["d2_recalibrated_matched"]}

    sym_chem_rows: list[dict] = []
    vterm_rows: list[dict] = []
    pidd_vs_xu4_ci_rows: list[dict] = []
    dm_rows: list[dict] = []

    for market_key, csv_path in MARKETS:
        print(f"=== {market_key} ===", flush=True)
        std_params = MARKET_PARAMS[market_key]
        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        prices = df["price"].to_numpy(dtype=float)
        timestamps = pd.DatetimeIndex(df["timestamp"])
        eval_start_idx = int(np.argmax(timestamps >= pd.Timestamp("2025-01-01 00:00:00")))
        y_true = prices[eval_start_idx:]

        npz_path = RESULTS / f"m2_predictions_{market_key.lower()}.npz"
        with np.load(npz_path, allow_pickle=True) as npz:
            mini_pred = npz["Chronos-Bolt-Mini__pred"].astype(float)
            mini_dist = {
                "q10": npz["Chronos-Bolt-Mini__q10"].astype(float),
                "q50": mini_pred,
                "q90": npz["Chronos-Bolt-Mini__q90"].astype(float),
                "p_exp": npz["Chronos-Bolt-Mini__p_exp"].astype(float),
            }

            # V4-1 Symmetric chemical baselines on Chronos-Bolt-Mini
            for l_name, c_params in [
                ("SemiEmp_mid", replace(std_params, cal_base_annual=0.012, cal_soc_beta=1.2, cycles_at_80dod=5000.0, dod_exponent=1.7)),
                ("LFP_low_soc_sens", replace(std_params, cal_base_annual=0.010, cal_soc_beta=0.6, cycles_at_80dod=6000.0, dod_exponent=1.5)),
            ]:
                m_lin, _, _, _ = simulate_forecast_schedule(
                    mini_pred, y_true, prices, eval_start_idx, c_params, mode="linear_deg", dist_info=None
                )
                m_xu4 = simulate_xu4_for_params(mini_pred, y_true, c_params)
                pidd_m = d2m[(l_name, market_key)]
                sym_chem_rows.append({
                    "ledger": l_name,
                    "market": market_key,
                    "currency": std_params.currency,
                    "c_lin_matched": round(c_params.linear_deg_cost_per_mwh, 2),
                    "linear_matched_net": m_lin["true_net_profit"],
                    "xu4_matched_net": m_xu4["true_net_profit"],
                    "pidd_matched_net": pidd_m["true_net_profit"],
                    "pidd_gain_vs_lin_m": round(pidd_m["true_net_profit"] - m_lin["true_net_profit"], 2),
                    "pidd_gain_vs_xu4_m": round(pidd_m["true_net_profit"] - m_xu4["true_net_profit"], 2),
                })

            # V4-2 Linear-Deg + V_term isolation (Mini & LightGBM-Quantile under Standard NMC)
            for mdl in ("Chronos-Bolt-Mini", "LightGBM-Quantile"):
                pred = npz[f"{mdl}__pred"].astype(float)
                n_hours = len(y_true)
                n_days = n_hours // 24
                e_cur = max(0.0, (std_params.soc_init - std_params.soc_min) * std_params.e_nom_mwh)
                pc_all = np.zeros(n_hours, dtype=float)
                pd_all = np.zeros(n_hours, dtype=float)
                soc_traj = np.empty(n_hours + 1, dtype=float)
                soc_traj[0] = std_params.soc_init
                for d in range(n_days):
                    s, e = d * 24, (d + 1) * 24
                    gs = eval_start_idx + s
                    h7 = prices[max(0, gs - 168) : gs]
                    pc, pd_out, soc_next, e_cur = solve_day_linear_vterm(pred[s:e], h7, e_cur, std_params)
                    pc_all[s:e] = pc
                    pd_all[s:e] = pd_out
                    soc_traj[s + 1 : e + 1] = soc_next
                m_vt = evaluate_operation(y_true, pc_all, pd_all, soc_traj, std_params)
                vterm_rows.append({
                    "market": market_key,
                    "currency": std_params.currency,
                    "model": mdl,
                    "linear_vterm_net": m_vt["true_net_profit"],
                    "linear_vterm_gross": m_vt["gross_profit"],
                    "linear_vterm_cyc": m_vt["cyclic_aging_cost"],
                    "linear_vterm_cal": m_vt["calendar_aging_cost"],
                })

            # V4-3 PIDD v2 vs Xu 4-Layer paired block bootstrap on Chronos-Bolt-Mini
            pc_xu, pd_xu, soc_xu, _ = simulate_strategy("xu_pwl_cyc_only", mini_pred, y_true, prices, eval_start_idx, std_params, mini_dist)
            m_xu_std = evaluate_operation(y_true, pc_xu, pd_xu, soc_xu, std_params)
            dn_pidd = npz["Chronos-Bolt-Mini__pidd_full__daily_net"]
            ci_xu = paired_block_bootstrap(dn_pidd, m_xu_std["daily_net"], block_len=7, n_boot=5000, seed=42)
            pidd_vs_xu4_ci_rows.append({
                "market": market_key,
                "currency": std_params.currency,
                "comparison": "PIDD_v2_vs_Xu4Layer__Chronos-Bolt-Mini",
                **ci_xu,
            })

            # Diebold-Mariano tests on SA1 MAE differences (and all markets for reference)
            lear_pred = npz["LEAR-Ridge__pred"].astype(float)
            lgb_pred = npz["LightGBM-Quantile__pred"].astype(float)
            for lbl, pa, pb in [
                ("Chronos-Bolt-Mini_vs_LEAR-Ridge", mini_pred, lear_pred),
                ("LightGBM-Quantile_vs_LEAR-Ridge", lgb_pred, lear_pred),
                ("LightGBM-Quantile_vs_Chronos-Bolt-Mini", lgb_pred, mini_pred),
            ]:
                dm_rows.append({
                    "market": market_key,
                    "comparison": lbl,
                    **dm_test_mae(y_true, pa, pb, lag=24),
                })

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "symmetric_chem_baselines": sym_chem_rows,
        "linear_plus_vterm": vterm_rows,
        "pidd_vs_xu4_paired_ci": pidd_vs_xu4_ci_rows,
        "dm_mae_tests": dm_rows,
    }
    out_path = RESULTS / "v4_symmetric_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== V4-1: Symmetric Chemistry Baselines ===")
    for r in sym_chem_rows:
        print(f"{r['ledger']:<17} | {r['market']:<9} | Lin_m={r['linear_matched_net']:>9.1f} | Xu4_m={r['xu4_matched_net']:>9.1f} | PIDD_m={r['pidd_matched_net']:>9.1f} | dXu4={r['pidd_gain_vs_xu4_m']:>+8.1f}")
    print("\n=== V4-2: Linear-Deg + V_term ===")
    for r in vterm_rows:
        print(f"{r['market']:<9} | {r['model']:<18} | Lin+Vterm={r['linear_vterm_net']:>9.1f}")
    print("\n=== V4-3A: PIDD v2 vs Xu 4-Layer Paired CI ===")
    for r in pidd_vs_xu4_ci_rows:
        print(f"{r['market']:<9} | obs={r['observed_annual_diff']:>+8.1f} | 95%CI=[{r['ci95_low']:>+8.1f}, {r['ci95_high']:>+8.1f}] | p={r['p_value_two_sided']}")
    print("\n=== V4-3B: DM Tests (SA1) ===")
    for r in dm_rows:
        if r["market"] == "AEMO_SA1":
            print(r)


if __name__ == "__main__":
    main()

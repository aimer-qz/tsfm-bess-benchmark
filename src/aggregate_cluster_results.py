"""阶段 1（Milestone 3）：幂等汇总云端 auto-math-cluster 两批论文压测分片结果。

读取：
- D:\\AntigravityWorkspace\\auto-math-cluster\\results\\track_b_bess_sensitivity_megagrid\\shard_*.json
- D:\\AntigravityWorkspace\\auto-math-cluster\\results\\track_a_bess_bootstrap_stress\\shard_*.json

输出：
- results/m3_sensitivity_summary.csv
- results/m3_sensitivity_overview.json
- results/m3_bootstrap_summary.csv
- results/m3_bootstrap_overview.json
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BENCH_ROOT = Path(__file__).resolve().parents[1]
RESULTS = BENCH_ROOT / "results"
CLUSTER_RESULTS = Path(r"D:\AntigravityWorkspace\auto-math-cluster\results")


def aggregate_sensitivity() -> dict[str, Any]:
    sdir = CLUSTER_RESULTS / "track_b_bess_sensitivity_megagrid"
    files = sorted(sdir.glob("shard_*.json")) if sdir.exists() else []
    workers = Counter()
    engines = Counter()
    latest_utc = ""
    rows: list[dict[str, Any]] = []

    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        workers[str(obj.get("worker_id", "unknown"))] += 1
        engines[str(obj.get("engine", "unknown"))] += 1
        ts = str(obj.get("finished_at_utc", ""))
        if ts > latest_utc:
            latest_utc = ts
        for rec in obj.get("records", []):
            flat = {
                "year": str(rec["year"]),
                "group": rec["group"],
                "market": rec["market"],
                "currency": rec["currency"],
                "model": rec["model"],
                "rep_cost_per_kwh": float(rec["rep_cost_per_kwh"]),
                "cycles_at_80dod": float(rec["cycles_at_80dod"]),
                "dod_exponent": float(rec["dod_exponent"]),
                "eta": float(rec["eta"]),
                "cal_scale": float(rec["cal_scale"]),
                "duration_h": float(rec["duration_h"]),
                "eval_hours": int(rec["eval_hours"]),
                "pidd_gain_vs_linear": float(rec["pidd_gain_vs_linear"]),
                "pidd_gain_vs_naive": float(rec["pidd_gain_vs_naive"]),
                "neg_mwh_delta_vs_linear": float(rec["neg_mwh_delta_vs_linear"]),
            }
            for mode in ("naive", "linear_deg", "pidd_full"):
                mm = rec["modes"][mode]
                flat[f"{mode}_net"] = float(mm["true_net_profit"])
                flat[f"{mode}_gross"] = float(mm["gross_profit"])
                flat[f"{mode}_cyc_cost"] = float(mm["cyclic_aging_cost"])
                flat[f"{mode}_cal_cost"] = float(mm["calendar_aging_cost"])
                flat[f"{mode}_excess_cal"] = float(mm["excess_cal_cost"])
                flat[f"{mode}_efc"] = float(mm["efc"])
                flat[f"{mode}_high_soc_pct"] = float(mm["high_soc_pct"])
                flat[f"{mode}_neg_mwh"] = float(mm["neg_price_charge_mwh"])
                flat[f"{mode}_neg_rev"] = float(mm["neg_price_revenue"])
                flat[f"{mode}_breakeven_10k"] = float(mm["breakeven_cap_payment"]["10000"])
                flat[f"{mode}_breakeven_20k"] = float(mm["breakeven_cap_payment"]["20000"])
            rows.append(flat)

    df = pd.DataFrame(rows)
    out_csv = RESULTS / "m3_sensitivity_summary.csv"
    df.to_csv(out_csv, index=False)

    overview: dict[str, Any] = {
        "shards_done": len(files),
        "shards_total": 400,
        "completion_pct": round(100.0 * len(files) / 400.0, 2),
        "records_count": len(df),
        "workers": dict(workers),
        "engines": dict(engines),
        "latest_finished_utc": latest_utc,
        "global_pidd_win_rate_vs_linear_pct": round(100.0 * float((df["pidd_gain_vs_linear"] > 0).mean()), 2) if len(df) else 0.0,
        "global_pidd_win_rate_vs_naive_pct": round(100.0 * float((df["pidd_gain_vs_naive"] > 0).mean()), 2) if len(df) else 0.0,
        "by_year_and_market": [],
        "by_cal_scale": [],
        "by_rep_cost": [],
    }

    if len(df) > 0:
        for (yr, mkt), sub in df.groupby(["year", "market"], sort=True):
            overview["by_year_and_market"].append({
                "year": yr,
                "market": mkt,
                "currency": sub["currency"].iloc[0],
                "n_configs": int(len(sub)),
                "win_rate_vs_linear_pct": round(100.0 * float((sub["pidd_gain_vs_linear"] > 0).mean()), 2),
                "win_rate_vs_naive_pct": round(100.0 * float((sub["pidd_gain_vs_naive"] > 0).mean()), 2),
                "mean_gain_vs_linear": round(float(sub["pidd_gain_vs_linear"].mean()), 2),
                "mean_pidd_net": round(float(sub["pidd_full_net"].mean()), 2),
                "mean_linear_net": round(float(sub["linear_deg_net"].mean()), 2),
                "pidd_positive_rate_pct": round(100.0 * float((sub["pidd_full_net"] > 0).mean()), 2),
                "linear_positive_rate_pct": round(100.0 * float((sub["linear_deg_net"] > 0).mean()), 2),
                "pidd_net_p05": round(float(np.percentile(sub["pidd_full_net"], 5)), 2),
                "pidd_net_p50": round(float(np.percentile(sub["pidd_full_net"], 50)), 2),
                "pidd_net_p95": round(float(np.percentile(sub["pidd_full_net"], 95)), 2),
                "mean_pidd_neg_mwh": round(float(sub["pidd_full_neg_mwh"].mean()), 2),
                "mean_pidd_breakeven_10k": round(float(sub["pidd_full_breakeven_10k"].mean()), 2),
            })

        for (cs, cur), sub in df.groupby(["cal_scale", "currency"], sort=True):
            overview["by_cal_scale"].append({
                "cal_scale": float(cs),
                "currency": str(cur),
                "n_configs": int(len(sub)),
                "win_rate_vs_linear_pct": round(100.0 * float((sub["pidd_gain_vs_linear"] > 0).mean()), 2),
                "mean_pidd_net": round(float(sub["pidd_full_net"].mean()), 2),
                "mean_linear_net": round(float(sub["linear_deg_net"].mean()), 2),
                "pidd_positive_rate_pct": round(100.0 * float((sub["pidd_full_net"] > 0).mean()), 2),
            })

        for (rc, cur), sub in df.groupby(["rep_cost_per_kwh", "currency"], sort=True):
            overview["by_rep_cost"].append({
                "rep_cost_per_kwh": float(rc),
                "currency": str(cur),
                "n_configs": int(len(sub)),
                "win_rate_vs_linear_pct": round(100.0 * float((sub["pidd_gain_vs_linear"] > 0).mean()), 2),
                "mean_pidd_net": round(float(sub["pidd_full_net"].mean()), 2),
                "mean_linear_net": round(float(sub["linear_deg_net"].mean()), 2),
                "pidd_positive_rate_pct": round(100.0 * float((sub["pidd_full_net"] > 0).mean()), 2),
            })

    (RESULTS / "m3_sensitivity_overview.json").write_text(
        json.dumps(overview, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return overview


def aggregate_bootstrap() -> dict[str, Any]:
    bdir = CLUSTER_RESULTS / "track_a_bess_bootstrap_stress"
    files = sorted(bdir.glob("shard_*.json")) if bdir.exists() else []
    workers = Counter()
    engines = Counter()
    latest_utc = ""

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    total_scenarios = 0

    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        workers[str(obj.get("worker_id", "unknown"))] += 1
        engines[str(obj.get("engine", "unknown"))] += 1
        ts = str(obj.get("finished_at_utc", ""))
        if ts > latest_utc:
            latest_utc = ts
        total_scenarios += int(obj.get("scenarios_count", 0))
        grouped[(obj["market"], obj["model"], obj["regime"])].append(obj)

    summary_rows = []
    for (mkt, mdl, reg), items in sorted(grouped.items()):
        weights = np.array([float(x["scenarios_count"]) for x in items], dtype=float)
        wsum = float(np.sum(weights))

        def wavg(getter) -> float:
            vals = np.array([float(getter(x)) for x in items], dtype=float)
            return float(np.sum(vals * weights) / wsum)

        row = {
            "market": mkt,
            "currency": items[0]["currency"],
            "model": mdl,
            "regime": reg,
            "shards_count": len(items),
            "total_scenarios": int(wsum),
            "win_rate_pidd_vs_linear_pct": round(wavg(lambda x: x["win_rate_pidd_vs_linear_pct"]), 2),
            "win_rate_pidd_vs_naive_pct": round(wavg(lambda x: x["win_rate_pidd_vs_naive_pct"]), 2),
            "pidd_positive_rate_pct": round(wavg(lambda x: x["pidd_positive_rate_pct"]), 2),
            "linear_positive_rate_pct": round(wavg(lambda x: x["linear_positive_rate_pct"]), 2),
            "gain_vs_lin_mean": round(wavg(lambda x: x["pidd_gain_vs_linear_dist"]["mean"]), 2),
            "gain_vs_lin_p05": round(wavg(lambda x: x["pidd_gain_vs_linear_dist"]["p05"]), 2),
            "gain_vs_lin_p50": round(wavg(lambda x: x["pidd_gain_vs_linear_dist"]["p50"]), 2),
            "gain_vs_lin_p95": round(wavg(lambda x: x["pidd_gain_vs_linear_dist"]["p95"]), 2),
            "pidd_net_mean": round(wavg(lambda x: x["mode_summaries"]["pidd_full"]["true_net_profit"]["mean"]), 2),
            "pidd_net_cvar5": round(wavg(lambda x: x["mode_summaries"]["pidd_full"]["true_net_profit"]["cvar5"]), 2),
            "linear_net_mean": round(wavg(lambda x: x["mode_summaries"]["linear_deg"]["true_net_profit"]["mean"]), 2),
            "linear_net_cvar5": round(wavg(lambda x: x["mode_summaries"]["linear_deg"]["true_net_profit"]["cvar5"]), 2),
            "naive_net_mean": round(wavg(lambda x: x["mode_summaries"]["naive"]["true_net_profit"]["mean"]), 2),
            "pidd_max_dd": round(wavg(lambda x: x["mode_summaries"]["pidd_full"]["avg_max_drawdown"]), 2),
            "linear_max_dd": round(wavg(lambda x: x["mode_summaries"]["linear_deg"]["avg_max_drawdown"]), 2),
            "pidd_high_soc_pct": round(wavg(lambda x: x["mode_summaries"]["pidd_full"]["avg_high_soc_pct"]), 2),
            "linear_high_soc_pct": round(wavg(lambda x: x["mode_summaries"]["linear_deg"]["avg_high_soc_pct"]), 2),
            "pidd_neg_mwh": round(wavg(lambda x: x["mode_summaries"]["pidd_full"]["avg_neg_price_charge_mwh"]), 2),
            "linear_neg_mwh": round(wavg(lambda x: x["mode_summaries"]["linear_deg"]["avg_neg_price_charge_mwh"]), 2),
        }
        summary_rows.append(row)

    df_b = pd.DataFrame(summary_rows)
    df_b.to_csv(RESULTS / "m3_bootstrap_summary.csv", index=False)

    total_scen_sum = float(df_b["total_scenarios"].sum()) if len(df_b) else 0.0
    weighted_vs_lin = (
        round(float((df_b["win_rate_pidd_vs_linear_pct"] * df_b["total_scenarios"]).sum() / total_scen_sum), 2)
        if total_scen_sum > 0
        else 0.0
    )
    weighted_vs_nai = (
        round(float((df_b["win_rate_pidd_vs_naive_pct"] * df_b["total_scenarios"]).sum() / total_scen_sum), 2)
        if total_scen_sum > 0
        else 0.0
    )

    overview = {
        "shards_done": len(files),
        "shards_total": 500,
        "completion_pct": round(100.0 * len(files) / 500.0, 2),
        "total_scenarios_simulated": total_scenarios,
        "combo_groups_covered": len(df_b),
        "combo_groups_total": 40,
        "workers": dict(workers),
        "engines": dict(engines),
        "latest_finished_utc": latest_utc,
        "overall_win_rate_pidd_vs_linear_pct": round(float(df_b["win_rate_pidd_vs_linear_pct"].mean()), 2) if len(df_b) else 0.0,
        "overall_win_rate_pidd_vs_naive_pct": round(float(df_b["win_rate_pidd_vs_naive_pct"].mean()), 2) if len(df_b) else 0.0,
        "overall_win_rate_weighted_vs_linear_pct": weighted_vs_lin,
        "overall_win_rate_weighted_vs_naive_pct": weighted_vs_nai,
        "by_market": [],
    }
    if len(df_b) > 0:
        for mkt, sub in df_b.groupby("market", sort=True):
            overview["by_market"].append({
                "market": mkt,
                "currency": sub["currency"].iloc[0],
                "scenarios": int(sub["total_scenarios"].sum()),
                "avg_win_rate_vs_linear_pct": round(float(sub["win_rate_pidd_vs_linear_pct"].mean()), 2),
                "avg_win_rate_vs_naive_pct": round(float(sub["win_rate_pidd_vs_naive_pct"].mean()), 2),
                "avg_gain_vs_linear": round(float(sub["gain_vs_lin_mean"].mean()), 2),
                "avg_pidd_cvar5": round(float(sub["pidd_net_cvar5"].mean()), 2),
                "avg_linear_cvar5": round(float(sub["linear_net_cvar5"].mean()), 2),
            })

    (RESULTS / "m3_bootstrap_overview.json").write_text(
        json.dumps(overview, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return overview


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ov_s = aggregate_sensitivity()
    ov_b = aggregate_bootstrap()
    print("=== 敏感性网格汇总 ===", json.dumps(ov_s, indent=2, ensure_ascii=False))
    print("\n=== Bootstrap 压测汇总 ===", json.dumps(ov_b, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

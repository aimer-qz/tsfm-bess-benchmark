"""补充化学参数重标定实验 (PIDD_SE 与 PIDD_LFP) 并写入 v2_defense_summary.json。"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

BENCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_ROOT / "src"))

from bess_physics import MARKET_PARAMS, simulate_forecast_schedule

PROCESSED = BENCH_ROOT / "data" / "processed"
RESULTS = BENCH_ROOT / "results"

MARKETS: list[tuple[str, Path]] = [
    ("AEMO_SA1", PROCESSED / "aemo_sa1_hourly_2024_2025.csv"),
    ("AEMO_VIC1", PROCESSED / "aemo_vic1_hourly_2024_2025.csv"),
    ("DE_LU", PROCESSED / "de_lu_hourly_2024_2025.csv"),
    ("NL", PROCESSED / "nl_hourly_2024_2025.csv"),
]


def main() -> None:
    t0 = time.perf_counter()
    summary_path = RESULTS / "v2_defense_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    matched_rows: list[dict] = []
    model_name = "Chronos-Bolt-Mini"

    for market_key, csv_path in MARKETS:
        std_params = MARKET_PARAMS[market_key]
        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        prices = df["price"].to_numpy(dtype=float)
        timestamps = pd.DatetimeIndex(df["timestamp"])
        eval_start_idx = int(np.argmax(timestamps >= pd.Timestamp("2025-01-01 00:00:00")))
        y_true = prices[eval_start_idx:]

        npz_path = RESULTS / f"m2_predictions_{market_key.lower()}.npz"
        with np.load(npz_path, allow_pickle=True) as npz:
            pred = npz[f"{model_name}__pred"].astype(float)
            dist_info = {
                "q10": npz[f"{model_name}__q10"].astype(float),
                "q50": pred,
                "q90": npz[f"{model_name}__q90"].astype(float),
                "p_exp": npz[f"{model_name}__p_exp"].astype(float),
            }

        chem_specs = [
            (
                "SemiEmp_mid",
                replace(
                    std_params,
                    cal_base_annual=0.012,
                    cal_soc_beta=1.2,
                    cycles_at_80dod=5000.0,
                    dod_exponent=1.7,
                ),
            ),
            (
                "LFP_low_soc_sens",
                replace(
                    std_params,
                    cal_base_annual=0.010,
                    cal_soc_beta=0.6,
                    cycles_at_80dod=6000.0,
                    dod_exponent=1.5,
                ),
            ),
        ]

        for l_name, c_params in chem_specs:
            met, _, _, _ = simulate_forecast_schedule(
                pred_prices=pred,
                real_prices=y_true,
                hist_all_prices=prices,
                eval_start_idx=eval_start_idx,
                params=c_params,
                mode="pidd_full",
                dist_info=dist_info,
            )
            matched_rows.append({
                "ledger": l_name,
                "market": market_key,
                "currency": c_params.currency,
                "model": model_name,
                "strategy": "pidd_matched",
                "true_net_profit": met["true_net_profit"],
                "gross_profit": met["gross_profit"],
                "cyclic_aging_cost": met["cyclic_aging_cost"],
                "calendar_aging_cost": met["calendar_aging_cost"],
                "high_soc_pct": met["high_soc_pct"],
                "total_soh_fade_pct": met["total_soh_fade_pct"],
            })
            print(
                f"{l_name:<17} | {market_key:<9} | PIDD_match Net={met['true_net_profit']:>9.1f} "
                f"| G={met['gross_profit']:>9.1f} | Cyc={met['cyclic_aging_cost']:>8.1f} | Cal={met['calendar_aging_cost']:>8.1f}",
                flush=True,
            )

    summary["d2_recalibrated_matched"] = matched_rows
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated {summary_path} with d2_recalibrated_matched in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

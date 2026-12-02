# Beyond Point Accuracy: Completing the Physical Evaluation Boundary for Time-Series Foundation Models in Battery Energy Storage Arbitrage

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24754305.svg)](https://doi.org/10.5281/zenodo.24754305)

Cross-continental, zero-leakage benchmark auditing pretrained time-series foundation models (`Chronos-Bolt`), classical econometric baselines (`LEAR-Ridge`), and gradient-boosted quantile models (`LightGBM`) in merchant battery energy storage systems (BESS) under exact **ASTM E1049-85 rainflow cycle fatigue ($\text{DoD}^2$)** and **exponential SOC calendar degradation**.

---

## Key Empirical Findings (2024–2025, 70,176 Hourly Observations)

1. **The Profitability Illusion:** Under the zero-degradation dispatch assumption (`Naive-Opt`), even a `Perfect-Oracle` forecaster loses **-29,326 AUD** (`AEMO_SA1`), **-74,100 AUD** (`AEMO_VIC1`), **-37,048 EUR** (`DE-LU`), and **-37,610 EUR** (`NL`) in 2025 after accounting for nonlinear rainflow + calendar aging.
2. **Point Accuracy $\neq$ Arbitrage Profit:** In South Australia (`AEMO_SA1`), zero-shot `Chronos-Bolt-Mini` achieves lower MAE (`62.98` vs. `77.44` AUD/MWh) and higher negative-price F1 (`69.11%`) than `LEAR-Ridge`, yet earns less than half the net profit (`+8,183` vs. `+20,197` AUD) because conservative smoothing lowers extreme spike (`>300` AUD/MWh) recall from `46.62%` to `21.05%`.
3. **Inverse Parameter Scaling:** Increasing `Chronos-Bolt` scale from `Tiny` (8M) $\to$ `Mini` (20M) $\to$ `Small` (48M) monotonically decreases downstream net profit in volatile Australian markets (`+8,449` $\to$ `+8,183` $\to$ `+5,337` AUD in SA1; `+429` $\to$ `-107` $\to$ `-2,003` AUD in VIC1), while improving moderate European arbitrage (`+81` EUR in DE-LU).
4. **PIDD v2 Rescues Zero-Shot Models Without Retraining:**
   - **M1:** Integer-free 8-segment convex calendar penalty ($<0.33\%$ error) + causal 7-day terminal valuation;
   - **M2:** 4-layer analytical rainflow marginal energy bins ($[0.25, 0.75, 1.25, 1.75]\times c_{\text{lin}}$) + causal 30-day soft clipping;
   - **M3:** Unbiased 9-quantile distributional expectation $p_{\text{exp}}$.
   - **Result:** Flips zero-shot `Chronos-Bolt` from net losses (`-5,817` to `-18,876` AUD) into profits up to `+8,449` AUD in SA1, wins `97.58%` of `100,000` cross-week circular block bootstrap years across five volatility regimes (`100%` vs. `Naive-Opt`) with `50%–63%` CVaR-5% tail-loss reduction, and achieves a `95.78%` win rate across `1,020` dual-year multi-parameter sensitivity checks while boosting grid-friendly green absorption (`131.0 MWh/%SOH` in SA1 and doubling European efficiency over `Naive-Opt`).
5. **Exogenous Demand Residual Fusion:** Pairing frozen zero-shot `Chronos-Bolt-Mini` with causal regional grid demand (`LagDemand` / `2.5% DayAhead` / `Oracle`) doubles extreme spike recall (`21.05%` $\to$ `49.62%–52.63%` in SA1) and swings `AEMO_VIC1` from `-107` to `+5,546` AUD, while `LightGBM-Q + DayAhead(2.5%)` reaches `+33,118` AUD in SA1.

---

## Quick Reproduction (4 Steps)

```bash
# 1. Verify environment & electrochemical physics self-tests (HiGHS MILP built into scipy)
python src/check_env.py
python src/bess_physics.py

# 2. Download & aggregate official 2024-2025 hourly spot prices (70,176h total)
python src/download_data.py

# 3. Run full 4-market x 8-model benchmark & MILP ablations (use --reuse-preds to skip GPU inference)
python src/run_benchmark_m2.py
python src/run_exog_demand_exp.py

# 4. Aggregate distributed stress tests & render analytical summary plots
python src/aggregate_cluster_results.py
python src/plot_paper_figures_en.py
```

---

## Repository Structure

```text
tsfm-bess-benchmark/
├── data/processed/            # Cleaned 2024-2025 hourly prices (AEMO SA1/VIC1, DE-LU, NL)
├── src/
│   ├── check_env.py           # Environment & GPU check
│   ├── download_data.py       # Official AEMO & Fraunhofer Energy-Charts data pipeline
│   ├── bess_physics.py        # ASTM E1049-85 rainflow ledger & PIDD v2 HiGHS MILP solver
│   ├── run_benchmark_m2.py    # 4-market x 8-model 2025 benchmark & M1/M2/M3 ablations
│   ├── run_exog_demand_exp.py # AEMO system demand fusion & 2024 Chronos validation
│   ├── export_cluster_pack.py # Compressed zlib data exporter for distributed solvers
│   ├── aggregate_cluster_results.py # Distributed bootstrap & sensitivity aggregator
│   └── plot_paper_figures_en.py     # Publication vector chart renderer
├── results/                   # Reproducible CSV/JSON metrics & compressed prediction caches
├── requirements.txt           # Core reproducible Python dependencies
└── LICENSE                    # MIT License
```

---

## Citation & Manuscript Status

- **Manuscript (Under Peer Review):** *Beyond Point Accuracy: Completing the Physical Evaluation Boundary for Time-Series Foundation Models in Battery Energy Storage Arbitrage* — **Zherui Ma** (College of Chemistry and Chemical Engineering, Shaoxing University).
- **Permanent Archive (Zenodo DOI):** [`10.5281/zenodo.24754305`](https://doi.org/10.5281/zenodo.24754305) (archived from release `v1.0.0`).

---

## Data Attribution & License

- Market price and regional demand records originate from [AEMO NEM Aggregated Data](https://aemo.com.au/energy-systems/electricity/national-electricity-market-nem/data-nem/aggregated-data) and [Fraunhofer ISE Energy-Charts API](https://api.energy-charts.info/).
- Released under the [MIT License](LICENSE).

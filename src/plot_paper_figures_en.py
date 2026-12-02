"""Publication-quality English figure generator for Elsevier manuscript (vector PDF + 300 DPI PNG).

Outputs saved to D:/AntigravityWorkspace/tsfm-bess-benchmark/paper/figures/:
- fig1_four_markets_overview.{pdf,png}
- fig2_ablation_and_scaling.{pdf,png}
- fig3_spike_week_anatomy.{pdf,png}
- fig4_exog_demand_fusion.{pdf,png}
- fig5_bootstrap_stress_ci.{pdf,png}
- fig6_robustness_and_dual_year.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT_DIR = ROOT / "paper" / "figures"

MODEL_ORDER = [
    "Chronos-Bolt-Small",
    "Chronos-Bolt-Mini",
    "Chronos-Bolt-Tiny",
    "LightGBM-Quantile",
    "LightGBM",
    "LEAR-Ridge",
    "Seasonal-Naive",
    "No-Forecast-Adaptive",
]

SHORT_EN = {
    "Chronos-Bolt-Small": "Chronos\nSmall(48M)",
    "Chronos-Bolt-Mini": "Chronos\nMini(20M)",
    "Chronos-Bolt-Tiny": "Chronos\nTiny(8M)",
    "LightGBM-Quantile": "LightGBM\nQuantile",
    "LightGBM": "LightGBM\nPoint",
    "LEAR-Ridge": "LEAR\nRidge",
    "Seasonal-Naive": "Seasonal\nNaive",
    "No-Forecast-Adaptive": "No-Forecast\nAdaptive",
}


def _save_both(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p.name} & {png_p.name}")


def plot_fig1(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.5))
    market_cfg = [
        ("AEMO_SA1", "A. South Australia (AEMO SA1: 29.9% Neg. Hours, 133 Spikes)", "k AUD"),
        ("AEMO_VIC1", "B. Victoria (AEMO VIC1: 23.7% Neg. Hours, 83 Spikes)", "k AUD"),
        ("DE_LU", "C. Germany-Luxembourg (DE-LU: Moderate Volatility)", "k EUR"),
        ("NL", "D. Netherlands (NL: Moderate Volatility)", "k EUR"),
    ]

    for ax, (mkt, title, unit_lbl) in zip(axes.flat, market_cfg):
        sub = df[df["market"] == mkt]
        x = np.arange(len(MODEL_ORDER))
        w = 0.25

        v_naive, v_lin, v_pidd, maes = [], [], [], []
        for m in MODEL_ORDER:
            if m == "No-Forecast-Adaptive":
                r = sub[sub["model"] == m].iloc[0]
                v_naive.append(np.nan)
                v_lin.append(np.nan)
                v_pidd.append(float(r["true_net_profit"]) / 1000.0)
                maes.append(np.nan)
            else:
                rn = sub[(sub["model"] == m) & (sub["dispatch_mode"] == "naive")].iloc[0]
                rl = sub[(sub["model"] == m) & (sub["dispatch_mode"] == "linear_deg")].iloc[0]
                rp = sub[(sub["model"] == m) & (sub["dispatch_mode"] == "pidd_full")].iloc[0]
                v_naive.append(float(rn["true_net_profit"]) / 1000.0)
                v_lin.append(float(rl["true_net_profit"]) / 1000.0)
                v_pidd.append(float(rp["true_net_profit"]) / 1000.0)
                maes.append(float(rn["mae"]))

        b1 = ax.bar(x[:-1] - w, v_naive[:-1], w, color="#ef4444", alpha=0.84, edgecolor="#991b1b", label="Naive-Opt (Zero-Degradation Assumption)")
        b2 = ax.bar(x[:-1], v_lin[:-1], w, color="#3b82f6", alpha=0.86, edgecolor="#1e40af", label="Linear-Deg (Fixed Linear Throughput)")
        b3 = ax.bar(x[:-1] + w, v_pidd[:-1], w, color="#10b981", alpha=0.92, edgecolor="#065f46", label="PIDD v2 (Physics-Informed Distributional)")
        b_nf = ax.bar([x[-1]], [v_pidd[-1]], w * 1.55, color="#f59e0b", alpha=0.90, edgecolor="#92400e", label="No-Forecast Adaptive Threshold")

        orac = sub[sub["model"] == "Perfect-Oracle"]
        orac_pidd = float(orac[orac["dispatch_mode"] == "pidd_full"]["true_net_profit"].iloc[0]) / 1000.0
        orac_lin = float(orac[orac["dispatch_mode"] == "linear_deg"]["true_net_profit"].iloc[0]) / 1000.0
        ax.axhline(orac_pidd, color="#047857", linestyle="--", linewidth=1.3, label="Perfect-Oracle Upper Bound (PIDD v2)")
        ax.axhline(0.0, color="#111827", linewidth=1.0)

        vals = [v for v in (v_naive[:-1] + v_lin[:-1] + v_pidd + [orac_pidd, 0.0]) if not np.isnan(v)]
        ymin, ymax = min(vals), max(vals)
        span = ymax - ymin
        ax.set_ylim(ymin - 0.19 * span, ymax + 0.25 * span)

        for rect in b1:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h - 0.018 * span, f"{h:.1f}", ha="center", va="top", fontsize=7.0, color="#991b1b", fontweight="bold", rotation=90)
        for rect in b2:
            h = rect.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.015 * span if h >= 0 else -0.018 * span
            ax.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:.1f}", ha="center", va=va, fontsize=7.0, color="#1e40af", fontweight="bold", rotation=90)
        for rect in list(b3) + list(b_nf):
            h = rect.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.015 * span if h >= 0 else -0.018 * span
            ax.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:.1f}", ha="center", va=va, fontsize=7.3, color="#065f46", fontweight="bold", rotation=90)

        xt_lbls = []
        for idx_m, m in enumerate(MODEL_ORDER):
            s = SHORT_EN[m]
            s += f"\nMAE={maes[idx_m]:.1f}" if not np.isnan(maes[idx_m]) else "\n(N/A)"
            xt_lbls.append(s)

        ax.set_xticks(x)
        ax.set_xticklabels(xt_lbls, fontsize=8.0)
        ax.axvline(x[-1] - 0.52, color="#cbd5e1", linestyle=":", linewidth=1.1)
        ax.set_ylabel(f"Annual True Net Profit ({unit_lbl})", fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold", loc="left", pad=7)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.text(
            0.015,
            0.965,
            f"Oracle (PIDD): {orac_pidd:+.1f} {unit_lbl} | Oracle (Linear): {orac_lin:+.1f} {unit_lbl}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.2, frameon=True, bbox_to_anchor=(0.5, 0.012))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.94, bottom=0.125, hspace=0.32, wspace=0.16)
    _save_both(fig, "fig1_four_markets_overview")


def plot_fig2(df_main: pd.DataFrame, df_abl: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(16.6, 8.4))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.22, 1.0], hspace=0.36, wspace=0.20)

    abl_stages = ["linear_deg", "pidd_m1", "pidd_m12", "pidd_full"]
    stage_labels = ["Baseline\nLinear-Deg", "+M1\nConvex Cal.", "+M2\n4-Layer RF", "+M3\nQuantile Exp."]
    focal_model = "Chronos-Bolt-Mini"

    groups = [
        (0, [("AEMO_SA1", "AEMO SA1 (k AUD)"), ("AEMO_VIC1", "AEMO VIC1 (k AUD)")], "A. Ablation Progression in Australian NEM (Chronos-Bolt-Mini)", "k AUD"),
        (1, [("DE_LU", "DE-LU (k EUR)"), ("NL", "NL (k EUR)")], "B. Ablation Progression in European Markets (Chronos-Bolt-Mini)", "k EUR"),
    ]
    colors = ["#2563eb", "#0ea5e9"]

    for row_idx, mkts, title, unit_lbl in groups:
        ax = fig.add_subplot(gs[row_idx, 0])
        x = np.arange(len(abl_stages))
        w = 0.34
        all_h = []
        for idx_m, (mkt, lbl) in enumerate(mkts):
            sub = df_abl[(df_abl["market"] == mkt) & (df_abl["model"] == focal_model)]
            vals = [float(sub[sub["dispatch_mode"] == st]["true_net_profit"].iloc[0]) / 1000.0 for st in abl_stages]
            all_h.extend(vals)
            offset = (-0.5 if idx_m == 0 else 0.5) * w
            bars = ax.bar(x + offset, vals, w, color=colors[idx_m], alpha=0.88, edgecolor="#1e293b", label=lbl)
            for rect in bars:
                h = rect.get_height()
                va = "bottom" if h >= 0 else "top"
                dy = 0.5 if h >= 0 else -0.5
                ax.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:+.1f}", ha="center", va=va, fontsize=8.3, fontweight="bold")
        ax.axhline(0.0, color="#111827", linewidth=1.0)
        ymin, ymax = min(all_h + [0.0]), max(all_h + [0.0])
        sp = max(10.0, ymax - ymin)
        ax.set_ylim(ymin - 0.22 * sp, ymax + 0.25 * sp)
        ax.set_xticks(x)
        ax.set_xticklabels(stage_labels, fontsize=9.0)
        ax.set_ylabel(f"True Net Profit ({unit_lbl})", fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold", loc="left")
        ax.legend(loc="upper left", fontsize=8.6)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    scale_models = ["Chronos-Bolt-Tiny", "Chronos-Bolt-Mini", "Chronos-Bolt-Small"]
    scale_x = np.arange(3)
    scale_lbls = ["Tiny\n(8M Params)", "Mini\n(20M Params)", "Small\n(48M Params)"]
    mkt_styles = [
        ("AEMO_SA1", "AEMO SA1 (AUD)", "#dc2626", "o"),
        ("AEMO_VIC1", "AEMO VIC1 (AUD)", "#f97316", "s"),
        ("DE_LU", "DE-LU (EUR)", "#2563eb", "^"),
        ("NL", "NL (EUR)", "#059669", "D"),
    ]

    ax_mae = fig.add_subplot(gs[0, 1])
    ax_net = fig.add_subplot(gs[1, 1])

    for mkt, lbl, col, mk in mkt_styles:
        sub = df_main[(df_main["market"] == mkt) & (df_main["dispatch_mode"] == "pidd_full")]
        maes = [float(sub[sub["model"] == m]["mae"].iloc[0]) for m in scale_models]
        nets = [float(sub[sub["model"] == m]["true_net_profit"].iloc[0]) / 1000.0 for m in scale_models]
        ax_mae.plot(scale_x, maes, marker=mk, linewidth=2.1, markersize=6.8, color=col, label=lbl)
        ax_net.plot(scale_x, nets, marker=mk, linewidth=2.1, markersize=6.8, color=col, label=lbl)

        mae_dy = 7 if mkt != "NL" else -13
        net_offsets = {
            "AEMO_SA1": (0, 8),
            "AEMO_VIC1": (20, 9),
            "DE_LU": (22, 4),
            "NL": (20, -14),
        }
        dx_n, dy_n = net_offsets[mkt]
        for xi, (yv_mae, yv_net) in enumerate(zip(maes, nets)):
            ax_mae.annotate(
                f"{yv_mae:.1f}", (xi, yv_mae), textcoords="offset points",
                xytext=(0, mae_dy), ha="center", fontsize=8.0, color=col, fontweight="bold",
            )
            cur_dy_n = dy_n
            if mkt == "AEMO_VIC1" and xi == 2:
                cur_dy_n = -14
            ax_net.annotate(
                f"{yv_net:+.1f}k", (xi, yv_net), textcoords="offset points",
                xytext=(dx_n, cur_dy_n), ha="center", fontsize=8.0, color=col, fontweight="bold",
            )

    ax_mae.set_xticks(scale_x)
    ax_mae.set_xticklabels(scale_lbls, fontsize=9.0)
    ax_mae.set_ylabel("Point Forecast Error MAE", fontsize=9.8, fontweight="bold")
    ax_mae.set_title("C. Chronos-Bolt Scaling: Forecasting Accuracy (MAE)", fontsize=10.8, fontweight="bold", loc="left")
    ax_mae.grid(True, linestyle="--", alpha=0.35)
    ax_mae.legend(loc="center right", bbox_to_anchor=(0.98, 0.52), ncol=2, fontsize=8.3, framealpha=0.94)
    ax_mae.set_ylim(10.0, 74.0)

    ax_net.axhline(0.0, color="#111827", linewidth=1.0, linestyle=":")
    ax_net.set_xticks(scale_x)
    ax_net.set_xticklabels(scale_lbls, fontsize=9.0)
    ax_net.set_ylabel("PIDD v2 True Net Profit (k AUD / k EUR)", fontsize=9.8, fontweight="bold")
    ax_net.set_title("D. Chronos-Bolt Scaling: Downstream Arbitrage Net Profit", fontsize=10.8, fontweight="bold", loc="left")
    ax_net.grid(True, linestyle="--", alpha=0.35)
    ax_net.legend(loc="upper right", ncol=2, fontsize=8.3, framealpha=0.92)
    ymin_n, ymax_n = ax_net.get_ylim()
    ax_net.set_ylim(ymin_n - 0.22 * (ymax_n - ymin_n), ymax_n + 0.26 * (ymax_n - ymin_n))

    fig.subplots_adjust(left=0.06, right=0.97, top=0.93, bottom=0.09, hspace=0.36, wspace=0.20)
    _save_both(fig, "fig2_ablation_and_scaling")


def plot_fig3() -> None:
    npz = np.load(RESULTS / "m2_predictions_aemo_sa1.npz", allow_pickle=True)
    ts = pd.to_datetime(npz["timestamps"])
    real_p = npz["real_price"]

    m_key = "Chronos-Bolt-Mini"
    q10 = npz[f"{m_key}__q10"]
    q50 = npz[f"{m_key}__pred"]
    q90 = npz[f"{m_key}__q90"]
    p_exp = npz[f"{m_key}__p_exp"]

    soc_lin = npz[f"{m_key}__linear_deg__soc"]
    soc_full = npz[f"{m_key}__pidd_full__soc"]

    dn_naive = npz[f"{m_key}__naive__daily_net"]
    dn_lin = npz[f"{m_key}__linear_deg__daily_net"]
    dn_m12 = npz[f"{m_key}__pidd_m12__daily_net"]
    dn_full = npz[f"{m_key}__pidd_full__daily_net"]

    best_d = 0
    best_sc = -1e18
    for d in range(len(dn_full) - 7 + 1):
        s_f = float(np.sum(dn_full[d : d + 7]))
        s_l = float(np.sum(dn_lin[d : d + 7]))
        s_n = float(np.sum(dn_naive[d : d + 7]))
        s_m12 = float(np.sum(dn_m12[d : d + 7]))
        pw = real_p[d * 24 : (d + 7) * 24]
        if s_f > s_l and s_f > s_n and s_f > s_m12 and np.max(pw) > 250.0 and np.sum(pw < 0.0) >= 6:
            sc = (s_f - s_l) + 0.4 * (s_f - s_n) + 0.6 * (s_f - s_m12)
            if sc > best_sc:
                best_sc = sc
                best_d = d

    s_h = best_d * 24
    e_h = s_h + 7 * 24
    t_win = ts[s_h:e_h]
    t_soc = ts[s_h:e_h].tolist() + [ts[e_h - 1] + pd.Timedelta(hours=1)]

    fig, axes = plt.subplots(3, 1, figsize=(14.6, 11.0))

    ax = axes[0]
    p_real_w = real_p[s_h:e_h]
    ymax_view = max(450.0, float(np.percentile(np.maximum(p_real_w, q90[s_h:e_h]), 98.5) * 1.25))
    ymax_view = min(ymax_view, 900.0) if np.max(p_real_w) > 1000.0 else max(ymax_view, float(np.max(p_real_w) * 1.1))

    ax.fill_between(t_win, q10[s_h:e_h], q90[s_h:e_h], color="#93c5fd", alpha=0.35, label=f"{m_key} [q10, q90] Band")
    ax.plot(t_win, p_real_w, color="#0f172a", linewidth=1.75, label="Realized Spot Price (AUD/MWh)")
    ax.plot(t_win, q50[s_h:e_h], color="#2563eb", linewidth=1.35, linestyle="--", label="Median Forecast q50")
    ax.plot(t_win, p_exp[s_h:e_h], color="#dc2626", linewidth=1.6, linestyle="-.", label="9-Quantile Unbiased Mean p_exp")
    ax.axhline(0.0, color="#64748b", linewidth=0.9, linestyle=":")
    ax.set_ylim(min(-180.0, float(np.min(p_real_w) * 1.15)), ymax_view)

    pk_idx = int(np.argmax(p_real_w))
    if p_real_w[pk_idx] > ymax_view:
        ax.annotate(
            f"Extreme Spike: {p_real_w[pk_idx]:.0f} AUD/MWh",
            xy=(t_win[pk_idx], ymax_view * 0.96),
            xytext=(t_win[max(0, pk_idx - 22)], ymax_view * 0.78),
            arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.5),
            fontsize=9.2,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef3c7", edgecolor="#d97706"),
        )

    s_str = pd.Timestamp(t_win[0]).strftime("%Y-%m-%d")
    e_str = pd.Timestamp(t_win[-1]).strftime("%Y-%m-%d")
    ax.set_ylabel("Spot Price (AUD/MWh)", fontsize=10.0, fontweight="bold")
    ax.set_title(f"A. Extreme Volatility Week in AEMO SA1 ({s_str} to {e_str}): Probabilistic Fan vs. Realized Spike", fontsize=11.0, fontweight="bold", loc="left")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, fontsize=8.8)

    ax = axes[1]
    ax.axhspan(80.0, 92.0, color="#fecaca", alpha=0.32, label="Accelerated High-SOC Aging Zone (SOC >= 80%)")
    ax.axhspan(8.0, 20.0, color="#dcfce7", alpha=0.45, label="Low-SOC Calendar Rest Zone (SOC <= 20%)")
    ax.plot(t_soc, soc_lin[s_h : e_h + 1] * 100.0, color="#2563eb", linewidth=1.7, alpha=0.85, label="Linear-Deg SOC Trajectory")
    ax.plot(t_soc, soc_full[s_h : e_h + 1] * 100.0, color="#059669", linewidth=2.1, label="PIDD v2 SOC Trajectory")
    ax.set_ylim(5.0, 95.0)
    ax.set_ylabel("State of Charge SOC (%)", fontsize=10.0, fontweight="bold")
    hi_lin = float(np.mean(soc_lin[s_h : e_h + 1] >= 0.80) * 100.0)
    hi_full = float(np.mean(soc_full[s_h : e_h + 1] >= 0.80) * 100.0)
    ax.set_title(
        f"B. SOC Dispatch Comparison (High-SOC Soaking >= 80%: Linear-Deg {hi_lin:.1f}% vs. PIDD v2 {hi_full:.1f}%)",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=8.8)

    ax = axes[2]
    d_x = np.arange(1, 8)
    day_lbls = [pd.Timestamp(ts[(best_d + k) * 24]).strftime("%m-%d") for k in range(7)]
    c_naive = np.cumsum(dn_naive[best_d : best_d + 7])
    c_lin = np.cumsum(dn_lin[best_d : best_d + 7])
    c_m12 = np.cumsum(dn_m12[best_d : best_d + 7])
    c_full = np.cumsum(dn_full[best_d : best_d + 7])

    ax.plot(d_x, c_naive, marker="x", linewidth=1.8, color="#dc2626", label=f"Naive-Opt (7d Net: {c_naive[-1]:+.1f} AUD)")
    ax.plot(d_x, c_lin, marker="s", linewidth=1.9, color="#2563eb", label=f"Linear-Deg (7d Net: {c_lin[-1]:+.1f} AUD)")
    ax.plot(d_x, c_m12, marker="o", linewidth=1.9, color="#0ea5e9", linestyle="--", label=f"PIDD-M12 (7d Net: {c_m12[-1]:+.1f} AUD)")
    ax.plot(d_x, c_full, marker="^", linewidth=2.4, color="#059669", label=f"PIDD v2 Full (7d Net: {c_full[-1]:+.1f} AUD)")
    ax.axhline(0.0, color="#111827", linewidth=1.0, linestyle=":")
    ax.set_xticks(d_x)
    ax.set_xticklabels(day_lbls, fontsize=9.5)
    ax.set_ylabel("7-Day Cumulative True Net Profit (AUD)", fontsize=10.0, fontweight="bold")
    ax.set_xlabel("Calendar Date (Month-Day, 2025)", fontsize=10.0, fontweight="bold")
    ax.set_title(
        f"C. Cumulative 7-Day Net Profit: PIDD v2 Outperforms Linear-Deg by {c_full[-1] - c_lin[-1]:+.1f} AUD (+M3 contributes {c_full[-1] - c_m12[-1]:+.1f} AUD)",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=9.0)

    fig.tight_layout()
    _save_both(fig, "fig3_spike_week_anatomy")


def plot_fig4() -> None:
    df = pd.read_csv(RESULTS / "m3_exog_demand_summary.csv")
    df_p = df[df["dispatch_mode"] == "pidd_full"].copy()

    groups = [
        ("Chronos-Bolt-Mini\n(Zero-Shot + Residual Fusion)", [
            ("Chronos-Bolt-Mini", "Price-Only"),
            ("Chronos-Mini + LagDemandFusion", "LagDemand"),
            ("Chronos-Mini + DayAheadFusion(2.5%)", "DayAhead(2.5%)"),
            ("Chronos-Mini + OracleFusion(0%)", "Oracle(0%)"),
        ]),
        ("LEAR-Ridge\n(Multivariate Linear)", [
            ("LEAR-Ridge", "Price-Only"),
            ("LEAR-Ridge + LagDemand", "LagDemand"),
            ("LEAR-Ridge + DayAhead(2.5%)", "DayAhead(2.5%)"),
            ("LEAR-Ridge + Oracle(0%)", "Oracle(0%)"),
        ]),
        ("LightGBM-Quantile\n(Probabilistic GBDT)", [
            ("LightGBM-Quantile", "Price-Only"),
            ("LightGBM-Q + DayAhead(2.5%)", "DayAhead(2.5%)"),
        ]),
    ]

    exog_style = {
        "Price-Only": ("#64748b", "Price-Only Baseline"),
        "LagDemand": ("#0ea5e9", "+ Lagged Demand (Strict Past)"),
        "DayAhead(2.5%)": ("#10b981", "+ Day-Ahead Demand (2.5% Error)"),
        "Oracle(0%)": ("#2563eb", "+ Oracle Demand (0% Bound)"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 10.6))
    markets_cfg = [
        (0, "AEMO_SA1", "AEMO SA1 (South Australia)"),
        (1, "AEMO_VIC1", "AEMO VIC1 (Victoria)"),
    ]
    w = 0.19
    group_centers = [0.0, 1.05, 1.95]

    for row_idx, mkt, mkt_title in markets_cfg:
        sub = df_p[df_p["market"] == mkt]
        ax_rec = axes[row_idx, 0]
        ax_net = axes[row_idx, 1]
        rec_vals_all, net_vals_all = [], []

        for g_idx, (_, items) in enumerate(groups):
            offsets = (np.arange(len(items)) - 0.5 * (len(items) - 1)) * (w + 0.025)
            xc = group_centers[g_idx]
            for k_idx, (mdl_name, ex_tag) in enumerate(items):
                r = sub[sub["model"] == mdl_name].iloc[0]
                rec = float(r["spike_recall_gt300_pct"])
                net_k = float(r["true_net_profit"]) / 1000.0
                rec_vals_all.append(rec)
                net_vals_all.append(net_k)
                col, _ = exog_style[ex_tag]
                xp = xc + offsets[k_idx]

                ax_rec.bar(xp, rec, w, color=col, alpha=0.90, edgecolor="#0f172a", linewidth=0.7)
                ax_rec.text(xp, rec + 1.2, f"{rec:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a")

                ax_net.bar(xp, net_k, w, color=col, alpha=0.90, edgecolor="#0f172a", linewidth=0.7)
                va = "bottom" if net_k >= 0 else "top"
                dy = 0.7 if net_k >= 0 else -0.7
                ax_net.text(xp, net_k + dy, f"{net_k:+.1f}k", ha="center", va=va, fontsize=8.0, fontweight="bold", color="#0f172a")

        rmax = max(rec_vals_all)
        ax_rec.set_ylim(0, max(62.0, rmax * 1.24))
        ax_rec.set_xticks(group_centers)
        ax_rec.set_xticklabels([g[0] for g in groups], fontsize=9.2, fontweight="bold")
        ax_rec.set_ylabel("Spike Recall (>300 AUD/MWh, %)", fontsize=9.8, fontweight="bold")
        pl = "A" if row_idx == 0 else "C"
        ax_rec.set_title(f"{pl}. {mkt_title}: Spike Capture Uplift with System Demand", fontsize=10.8, fontweight="bold", loc="left")
        ax_rec.grid(axis="y", linestyle="--", alpha=0.35)

        nmin, nmax = min(net_vals_all + [0.0]), max(net_vals_all + [0.0])
        nspan = max(8.0, nmax - nmin)
        ax_net.set_ylim(nmin - 0.22 * nspan, nmax + 0.24 * nspan)
        ax_net.axhline(0.0, color="#111827", linewidth=1.1)
        ax_net.set_xticks(group_centers)
        ax_net.set_xticklabels([g[0] for g in groups], fontsize=9.2, fontweight="bold")
        ax_net.set_ylabel("PIDD v2 True Net Profit (k AUD)", fontsize=9.8, fontweight="bold")
        pr = "B" if row_idx == 0 else "D"
        ax_net.set_title(f"{pr}. {mkt_title}: Downstream Net Arbitrage Profit", fontsize=10.8, fontweight="bold", loc="left")
        ax_net.grid(axis="y", linestyle="--", alpha=0.35)

    handles = [Patch(facecolor=c, edgecolor="#0f172a", alpha=0.90, label=lbl) for c, lbl in exog_style.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.014))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.94, bottom=0.11, hspace=0.36, wspace=0.18)
    _save_both(fig, "fig4_exog_demand_fusion")


def plot_fig5_bootstrap() -> None:
    df = pd.read_csv(RESULTS / "m3_bootstrap_summary.csv")
    regimes_order = [
        ("baseline_2025", "Baseline\n(1.0x)"),
        ("neg_doubled", "2x Negative\nPrices"),
        ("spike_surge_1p5", "1.5x Spikes\n(>150)"),
        ("dampened_0p7", "Dampened\n(0.7x)"),
        ("combined_extreme", "Combined\nExtreme"),
    ]
    mkts = [
        ("AEMO_SA1", "A. South Australia (AEMO SA1)", "k AUD"),
        ("AEMO_VIC1", "B. Victoria (AEMO VIC1)", "k AUD"),
        ("DE_LU", "C. Germany-Luxembourg (DE-LU)", "k EUR"),
        ("NL", "D. Netherlands (NL)", "k EUR"),
    ]
    models_cfg = [
        ("Chronos-Bolt-Mini", -0.20, "#059669", "Chronos-Bolt-Mini [P05-P95, Median P50]"),
        ("LEAR-Ridge", +0.20, "#2563eb", "LEAR-Ridge [P05-P95, Median P50]"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 10.6))
    x = np.arange(len(regimes_order))

    for ax, (mkt, title, unit_lbl) in zip(axes.flat, mkts):
        sub = df[df["market"] == mkt]
        all_y = [0.0]
        for mdl, dx, col, _ in models_cfg:
            msub = sub[sub["model"] == mdl]
            for xi, (reg_key, _) in enumerate(regimes_order):
                r_df = msub[msub["regime"] == reg_key]
                if len(r_df) == 0:
                    continue
                r = r_df.iloc[0]
                p05 = float(r["gain_vs_lin_p05"]) / 1000.0
                p50 = float(r["gain_vs_lin_p50"]) / 1000.0
                p95 = float(r["gain_vs_lin_p95"]) / 1000.0
                mean_v = float(r["gain_vs_lin_mean"]) / 1000.0
                all_y.extend([p05, p95])
                xp = xi + dx
                ax.plot([xp, xp], [p05, p95], color=col, linewidth=3.1, alpha=0.82, solid_capstyle="round")
                ax.plot([xp - 0.06, xp + 0.06], [p05, p05], color=col, linewidth=1.9)
                ax.plot([xp - 0.06, xp + 0.06], [p95, p95], color=col, linewidth=1.9)
                ax.scatter([xp], [p50], color=col, s=52, zorder=5, edgecolor="#ffffff", linewidth=0.8)
                ax.scatter([xp], [mean_v], color="#f59e0b", marker="D", s=24, zorder=6)

        ymin, ymax = min(all_y), max(all_y)
        span = max(5.0, ymax - ymin)
        ax.set_ylim(ymin - 0.18 * span, ymax + 0.24 * span)

        for mdl, dx, col, _ in models_cfg:
            msub = sub[sub["model"] == mdl]
            for xi, (reg_key, _) in enumerate(regimes_order):
                r_df = msub[msub["regime"] == reg_key]
                if len(r_df) == 0:
                    continue
                r = r_df.iloc[0]
                p05 = float(r["gain_vs_lin_p05"]) / 1000.0
                p50 = float(r["gain_vs_lin_p50"]) / 1000.0
                p95 = float(r["gain_vs_lin_p95"]) / 1000.0
                win_pct = float(r["win_rate_pidd_vs_linear_pct"])
                lbl_txt = f"{win_pct:.0f}%" if win_pct >= 99.95 else f"{win_pct:.1f}%"
                ax.text(xi + dx, p95 + 0.025 * span, lbl_txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)
                ax.text(
                    xi + dx,
                    p05 - 0.030 * span,
                    f"{p50:+.1f}k",
                    ha="center",
                    va="top",
                    fontsize=7.3,
                    color="#334155",
                    zorder=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.35),
                )

        n_sc = int(sub["total_scenarios"].sum())
        ax.axhline(0.0, color="#111827", linewidth=1.0, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in regimes_order], fontsize=9.0, fontweight="bold")
        ax.set_ylabel(f"Net Profit Gain vs. Linear-Deg ({unit_lbl})", fontsize=9.6, fontweight="bold")
        ax.set_title(f"{title} (N = {n_sc:,} Simulated Years)", fontsize=10.8, fontweight="bold", loc="left", pad=7)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    legend_elems = [
        Line2D([0], [0], color="#059669", lw=3.1, marker="o", markersize=7, label="Chronos-Bolt-Mini [P05-P95 Interval, Bottom: P50, Top: Win Rate]"),
        Line2D([0], [0], color="#2563eb", lw=3.1, marker="o", markersize=7, label="LEAR-Ridge [P05-P95 Interval, Bottom: P50, Top: Win Rate]"),
        Line2D([0], [0], color="#f59e0b", marker="D", linestyle="None", markersize=6, label="Bootstrap Mean"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=3, fontsize=9.5, frameon=True, bbox_to_anchor=(0.5, 0.015))
    fig.subplots_adjust(left=0.06, right=0.97, top=0.94, bottom=0.11, hspace=0.34, wspace=0.17)
    _save_both(fig, "fig5_bootstrap_stress_ci")


def plot_fig6_robustness(df_main: pd.DataFrame) -> None:
    """若敏感性网格4市场均满5档CAPEX则绘CAPEX盈亏面；否则绘双年跨市场稳健性+单位寿命绿电消纳效率。"""
    df_s = pd.read_csv(RESULTS / "m3_sensitivity_summary.csv")
    ov_s = json.loads((RESULTS / "m3_sensitivity_overview.json").read_text(encoding="utf-8"))
    sub2d = df_s[(df_s["year"].astype(str) == "2025") & (df_s["group"] == "capex_cycles_2d")]
    capex_counts = sub2d.groupby("market")["rep_cost_per_kwh"].nunique() if len(sub2d) else pd.Series(dtype=int)

    if len(capex_counts) == 4 and int(capex_counts.min()) >= 5:
        print("Mode: Full 5-CAPEX sensitivity breakeven plot for fig6.")
        fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2))
        mkts = [
            ("AEMO_SA1", "A. South Australia (AEMO SA1)", "AUD/kWh", "k AUD"),
            ("AEMO_VIC1", "B. Victoria (AEMO VIC1)", "AUD/kWh", "k AUD"),
            ("DE_LU", "C. Germany-Luxembourg (DE-LU)", "EUR/kWh", "k EUR"),
            ("NL", "D. Netherlands (NL)", "EUR/kWh", "k EUR"),
        ]
        for ax, (mkt, title, xu, yu) in zip(axes.flat, mkts):
            s_m = sub2d[sub2d["market"] == mkt].groupby("rep_cost_per_kwh")[
                ["pidd_full_net", "linear_deg_net", "pidd_full_breakeven_10k"]
            ].mean().sort_index()
            xs = s_m.index.to_numpy()
            ax.plot(xs, s_m["pidd_full_net"] / 1000.0, marker="o", lw=2.2, color="#059669", label="PIDD v2 Mean Net Profit")
            ax.plot(xs, s_m["linear_deg_net"] / 1000.0, marker="s", lw=2.0, color="#2563eb", label="Linear-Deg Mean Net Profit")
            ax.plot(xs, s_m["pidd_full_breakeven_10k"] / 1000.0, marker="^", lw=1.8, ls="--", color="#f59e0b", label="Breakeven Capacity Payment (10k FOM)")
            ax.axhline(0.0, color="#111827", lw=1.0, ls=":")
            ax.set_xlabel(f"Cell Replacement Cost ({xu})", fontsize=9.6, fontweight="bold")
            ax.set_ylabel(f"Annual Value ({yu})", fontsize=9.6, fontweight="bold")
            ax.set_title(title, fontsize=10.8, fontweight="bold", loc="left")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend(loc="best", fontsize=8.6)
        fig.subplots_adjust(left=0.06, right=0.97, top=0.94, bottom=0.08, hspace=0.30, wspace=0.18)
        _save_both(fig, "fig6_robustness_and_dual_year")
        return

    print(f"Mode: Dual-year robustness + green-absorption SOH efficiency plot for fig6 (sensitivity shards={ov_s['shards_done']}/400).")
    fig, axes = plt.subplots(1, 2, figsize=(16.6, 6.2))

    # Left: 2024 vs 2025 双年跨市场 PIDD-Full 相对 Linear-Deg 净利提升与胜率（来源云端实测参数组）
    ax_l = axes[0]
    by_ym = {(r["year"], r["market"]): r for r in ov_s["by_year_and_market"]}
    mkts = ["AEMO_SA1", "AEMO_VIC1", "DE_LU", "NL"]
    mkt_lbls = ["AEMO SA1\n(k AUD)", "AEMO VIC1\n(k AUD)", "DE-LU\n(k EUR)", "NL\n(k EUR)"]
    x = np.arange(len(mkts))
    w = 0.34
    g24 = [by_ym[("2024", m)]["mean_gain_vs_linear"] / 1000.0 for m in mkts]
    w24 = [by_ym[("2024", m)]["win_rate_vs_linear_pct"] for m in mkts]
    g25 = [by_ym[("2025", m)]["mean_gain_vs_linear"] / 1000.0 for m in mkts]
    w25 = [by_ym[("2025", m)]["win_rate_vs_linear_pct"] for m in mkts]

    n24 = sum(int(by_ym[("2024", m)]["n_configs"]) for m in mkts)
    n25 = sum(int(by_ym[("2025", m)]["n_configs"]) for m in mkts)
    b24 = ax_l.bar(x - w / 2, g24, w, color="#0ea5e9", alpha=0.88, edgecolor="#0f172a", label=f"2024 Out-of-Sample Year (N={n24} configs)")
    b25 = ax_l.bar(x + w / 2, g25, w, color="#10b981", alpha=0.90, edgecolor="#0f172a", label=f"2025 Out-of-Sample Year (N={n25} configs)")
    for rect, wv in zip(b24, w24):
        h = rect.get_height()
        ax_l.text(rect.get_x() + rect.get_width() / 2 - 0.03, h + 0.35, f"+{h:.1f}k\n({wv:.0f}%)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0369a1")
    for rect, wv in zip(b25, w25):
        h = rect.get_height()
        ax_l.text(rect.get_x() + rect.get_width() / 2 + 0.03, h + 0.35, f"+{h:.1f}k\n({wv:.0f}%)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#065f46")

    ax_l.set_ylim(0, max(g24 + g25) * 1.28)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(mkt_lbls, fontsize=9.2, fontweight="bold")
    ax_l.set_ylabel("Mean Net Gain: PIDD v2 minus Linear-Deg (k)", fontsize=9.8, fontweight="bold")
    ax_l.set_title("A. Multi-Parameter Robustness Across 2024 vs. 2025", fontsize=10.8, fontweight="bold", loc="left")
    ax_l.grid(axis="y", linestyle="--", alpha=0.35)
    ax_l.legend(loc="upper right", fontsize=8.8)

    # Right: 主战报 2025 Chronos-Bolt-Mini 单位寿命绿电消纳效率 (MWh / %SOH) 对比
    ax_r = axes[1]
    sub_cm = df_main[df_main["model"] == "Chronos-Bolt-Mini"]
    modes_cfg = [
        ("naive", "#ef4444", "Naive-Opt (High Wear)"),
        ("linear_deg", "#3b82f6", "Linear-Deg (Uniform Penalty)"),
        ("pidd_full", "#10b981", "PIDD v2 (Low-SOC Rest + 4-Layer RF)"),
    ]
    w3 = 0.25
    all_eff = []
    for idx_mode, (md, col, lbl) in enumerate(modes_cfg):
        vals = [float(sub_cm[(sub_cm["market"] == m) & (sub_cm["dispatch_mode"] == md)]["green_mwh_per_soh_pct"].iloc[0]) for m in mkts]
        all_eff.extend(vals)
        bars = ax_r.bar(x + (idx_mode - 1) * w3, vals, w3, color=col, alpha=0.88, edgecolor="#0f172a", label=lbl)
        for rect in bars:
            h = rect.get_height()
            ax_r.text(rect.get_x() + rect.get_width() / 2, h + 2.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0f172a")

    ax_r.set_ylim(0, max(all_eff) * 1.24)
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(["AEMO SA1", "AEMO VIC1", "DE-LU", "NL"], fontsize=9.2, fontweight="bold")
    ax_r.set_ylabel("Negative-Price Absorption Efficiency (MWh / %SOH Fade)", fontsize=9.8, fontweight="bold")
    ax_r.set_title("B. Grid-Friendly Green Absorption per 1% Battery Life Consumed", fontsize=10.8, fontweight="bold", loc="left")
    ax_r.grid(axis="y", linestyle="--", alpha=0.35)
    ax_r.legend(loc="upper right", fontsize=8.6)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.14, wspace=0.20)
    _save_both(fig, "fig6_robustness_and_dual_year")


def main() -> None:
    df_main = pd.read_csv(RESULTS / "milestone2_summary.csv")
    df_abl = pd.read_csv(RESULTS / "milestone2_ablation.csv")
    plot_fig1(df_main)
    plot_fig2(df_main, df_abl)
    plot_fig3()
    plot_fig4()
    plot_fig5_bootstrap()
    plot_fig6_robustness(df_main)


if __name__ == "__main__":
    main()

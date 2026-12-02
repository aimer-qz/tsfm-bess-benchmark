"""步骤 6（Milestone 3）：绘制澳洲负荷融合与云端大规模压测高清战报图。

输出：
- figures/fig4_m3_exog_demand_fusion.png
- figures/fig5_m3_sensitivity_and_breakeven.png（仅在敏感性网格覆盖全部5档CAPEX时生成）
- figures/fig6_m3_bootstrap_stress_ci.png（Bootstrap 全40组已覆盖时生成）
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def plot_fig4_exog_demand() -> Path:
    """2×2 对比图：南澳 & 维州 引入全网用电负荷前后的尖峰召回率与年度真实净利跃迁。"""
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS / "m3_exog_demand_summary.csv")
    df_p = df[df["dispatch_mode"] == "pidd_full"].copy()

    # 3 个模型家族及其对应的各负荷版本
    groups = [
        ("Chronos-Bolt-Mini\n(零样本TSFM + 残差融合)", [
            ("Chronos-Bolt-Mini", "Price-Only"),
            ("Chronos-Mini + LagDemandFusion", "LagDemand"),
            ("Chronos-Mini + DayAheadFusion(2.5%)", "DayAhead(2.5%)"),
            ("Chronos-Mini + OracleFusion(0%)", "Oracle(0%)"),
        ]),
        ("LEAR-Ridge\n(多变量计量线性)", [
            ("LEAR-Ridge", "Price-Only"),
            ("LEAR-Ridge + LagDemand", "LagDemand"),
            ("LEAR-Ridge + DayAhead(2.5%)", "DayAhead(2.5%)"),
            ("LEAR-Ridge + Oracle(0%)", "Oracle(0%)"),
        ]),
        ("LightGBM-Quantile\n(分位数梯度提升树)", [
            ("LightGBM-Quantile", "Price-Only"),
            ("LightGBM-Q + DayAhead(2.5%)", "DayAhead(2.5%)"),
        ]),
    ]

    exog_style = {
        "Price-Only": ("#64748b", "仅历史电价 (Price-Only)"),
        "LagDemand": ("#0ea5e9", "+ 滞后负荷 (+LagDemand)"),
        "DayAhead(2.5%)": ("#10b981", "+ 日前负荷预调度 (±2.5%误差)"),
        "Oracle(0%)": ("#2563eb", "+ 无噪声真实负荷 (0%理论上界)"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(17.6, 11.2), dpi=220)
    markets_cfg = [
        (0, "AEMO_SA1", "澳大利亚南澳 AEMO SA1"),
        (1, "AEMO_VIC1", "澳大利亚维多利亚 AEMO VIC1"),
    ]

    w = 0.19
    group_centers = [0.0, 1.05, 1.95]

    for row_idx, mkt, mkt_title in markets_cfg:
        sub = df_p[df_p["market"] == mkt]
        ax_rec = axes[row_idx, 0]
        ax_net = axes[row_idx, 1]

        rec_vals_all = []
        net_vals_all = []

        for g_idx, (g_lbl, items) in enumerate(groups):
            n_it = len(items)
            offsets = (np.arange(n_it) - 0.5 * (n_it - 1)) * (w + 0.025)
            xc = group_centers[g_idx]

            for k_idx, (mdl_name, ex_tag) in enumerate(items):
                r = sub[sub["model"] == mdl_name].iloc[0]
                rec = float(r["spike_recall_gt300_pct"])
                net_k = float(r["true_net_profit"]) / 1000.0
                rec_vals_all.append(rec)
                net_vals_all.append(net_k)

                col, _ = exog_style[ex_tag]
                xp = xc + offsets[k_idx]

                b1 = ax_rec.bar(xp, rec, w, color=col, alpha=0.90, edgecolor="#0f172a", linewidth=0.7)
                ax_rec.text(
                    xp, rec + 1.2, f"{rec:.1f}%", ha="center", va="bottom",
                    fontsize=8.3, fontweight="bold", color="#0f172a",
                )

                b2 = ax_net.bar(xp, net_k, w, color=col, alpha=0.90, edgecolor="#0f172a", linewidth=0.7)
                va = "bottom" if net_k >= 0 else "top"
                dy = 0.8 if net_k >= 0 else -0.8
                ax_net.text(
                    xp, net_k + dy, f"{net_k:+.1f}k", ha="center", va=va,
                    fontsize=8.3, fontweight="bold", color="#0f172a",
                )

        # 左面板样式：尖峰召回率
        rmax = max(rec_vals_all)
        ax_rec.set_ylim(0, max(62.0, rmax * 1.25))
        ax_rec.set_xticks(group_centers)
        ax_rec.set_xticklabels([g[0] for g in groups], fontsize=9.8, fontweight="bold")
        ax_rec.set_ylabel(">300 AUD/MWh 暴涨尖峰召回率 (%)", fontsize=10.2, fontweight="bold")
        panel_l = "A" if row_idx == 0 else "C"
        ax_rec.set_title(f"{panel_l}. {mkt_title}：外生负荷对暴涨尖峰捕捉率的拉升", fontsize=11.5, fontweight="bold", loc="left", pad=8)
        ax_rec.grid(axis="y", linestyle="--", alpha=0.35)

        # 右面板样式：年度真实净利
        nmin, nmax = min(net_vals_all + [0.0]), max(net_vals_all + [0.0])
        nspan = max(8.0, nmax - nmin)
        ax_net.set_ylim(nmin - 0.22 * nspan, nmax + 0.24 * nspan)
        ax_net.axhline(0.0, color="#111827", linewidth=1.1)
        ax_net.set_xticks(group_centers)
        ax_net.set_xticklabels([g[0] for g in groups], fontsize=9.8, fontweight="bold")
        ax_net.set_ylabel("PIDD-Full 年度真实净收益 (千 AUD)", fontsize=10.2, fontweight="bold")
        panel_r = "B" if row_idx == 0 else "D"
        ax_net.set_title(f"{panel_r}. {mkt_title}：外生负荷融合后的真实净利变化", fontsize=11.5, fontweight="bold", loc="left", pad=8)
        ax_net.grid(axis="y", linestyle="--", alpha=0.35)

    handles = [Patch(facecolor=c, edgecolor="#0f172a", alpha=0.90, label=lbl) for c, lbl in exog_style.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=10.0, frameon=True, bbox_to_anchor=(0.5, 0.015))
    fig.suptitle(
        "图4 澳洲双市场引入全网负荷外生特征：Zero-Shot 大模型残差融合大幅拉升尖峰召回率与真实净利",
        fontsize=14.2,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.11, hspace=0.35, wspace=0.19)
    out_path = FIGURES / "fig4_m3_exog_demand_fusion.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def plot_fig6_bootstrap_ci() -> Path:
    """2×2 云端 40,600+ 场 Bootstrap 压力测试置信区间与胜率总览。"""
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS / "m3_bootstrap_summary.csv")
    ov = json.loads((RESULTS / "m3_bootstrap_overview.json").read_text(encoding="utf-8"))

    regimes_order = [
        ("baseline_2025", "2025基准\n(1.0x)"),
        ("neg_doubled", "负电价翻倍\n(2.0x Neg)"),
        ("spike_surge_1p5", "尖峰放大\n(1.5x >150)"),
        ("dampened_0p7", "温和波动\n(0.7x压缩)"),
        ("combined_extreme", "极化叠加\n(Neg+Spike)"),
    ]
    mkts = [
        ("AEMO_SA1", "A. 澳大利亚南澳 AEMO SA1", "千 AUD"),
        ("AEMO_VIC1", "B. 澳大利亚维多利亚 AEMO VIC1", "千 AUD"),
        ("DE_LU", "C. 德国 DE-LU 日前市场", "千 EUR"),
        ("NL", "D. 荷兰 NL 日前市场", "千 EUR"),
    ]
    models_cfg = [
        ("Chronos-Bolt-Mini", -0.17, "#059669", "Chronos-Bolt-Mini (零样本)"),
        ("LEAR-Ridge", +0.17, "#2563eb", "LEAR-Ridge (计量线性)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(18.0, 11.4), dpi=220)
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
                win_pct = float(r["win_rate_pidd_vs_linear_pct"])
                all_y.extend([p05, p95])

                xp = xi + dx
                ax.plot([xp, xp], [p05, p95], color=col, linewidth=3.2, alpha=0.82, solid_capstyle="round")
                ax.plot([xp - 0.06, xp + 0.06], [p05, p05], color=col, linewidth=2.0)
                ax.plot([xp - 0.06, xp + 0.06], [p95, p95], color=col, linewidth=2.0)
                ax.scatter([xp], [p50], color=col, s=55, zorder=5, edgecolor="#ffffff", linewidth=0.8)
                ax.scatter([xp], [mean_v], color="#f59e0b", marker="D", s=24, zorder=6)

        ymin, ymax = min(all_y), max(all_y)
        span = max(5.0, ymax - ymin)
        ax.set_ylim(ymin - 0.16 * span, ymax + 0.24 * span)
        for mdl, dx, col, _ in models_cfg:
            msub = sub[sub["model"] == mdl]
            for xi, (reg_key, _) in enumerate(regimes_order):
                r_df = msub[msub["regime"] == reg_key]
                if len(r_df) == 0:
                    continue
                r = r_df.iloc[0]
                p95 = float(r["gain_vs_lin_p95"]) / 1000.0
                p50 = float(r["gain_vs_lin_p50"]) / 1000.0
                win_pct = float(r["win_rate_pidd_vs_linear_pct"])
                lbl_txt = f"胜{win_pct:.0f}%" if win_pct >= 99.95 else f"胜{win_pct:.1f}%"
                ax.text(xi + dx, p95 + 0.025 * span, lbl_txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)
                ax.text(
                    xi + dx,
                    float(r["gain_vs_lin_p05"]) / 1000.0 - 0.032 * span,
                    f"P50:{p50:+.1f}k",
                    ha="center",
                    va="top",
                    fontsize=7.2,
                    color="#334155",
                    zorder=7,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.4),
                )

        n_sc = int(sub["total_scenarios"].sum())
        ax.axhline(0.0, color="#111827", linewidth=1.0, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in regimes_order], fontsize=9.2, fontweight="bold")
        ax.set_ylabel(f"PIDD 相对 Linear-Deg 净利增益 ({unit_lbl})", fontsize=10.0, fontweight="bold")
        ax.set_title(f"{title}（已验证 {n_sc:,} 场）", fontsize=11.5, fontweight="bold", loc="left", pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    legend_elems = [
        Line2D([0], [0], color="#059669", lw=3.2, marker="o", markersize=7, label="Chronos-Bolt-Mini [P05~P95 区间及P50中位数]"),
        Line2D([0], [0], color="#2563eb", lw=3.2, marker="o", markersize=7, label="LEAR-Ridge [P05~P95 区间及P50中位数]"),
        Line2D([0], [0], color="#f59e0b", marker="D", linestyle="None", markersize=6, label="样本均值 Mean"),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=3, fontsize=9.8, frameon=True, bbox_to_anchor=(0.5, 0.015))
    total_sc = int(ov["total_scenarios_simulated"])
    win_lin = float(ov["overall_win_rate_pidd_vs_linear_pct"])
    fig.suptitle(
        f"图6 云端 {total_sc:,} 场跨周 Bootstrap 与极端波动压测：PIDD 相对 Linear-Deg 综合胜率 {win_lin:.2f}%（对 Naive 为 100%）",
        fontsize=13.8,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.11, hspace=0.34, wspace=0.18)
    out_path = FIGURES / "fig6_m3_bootstrap_stress_ci.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def maybe_plot_fig5_sensitivity() -> Path | None:
    """当敏感性网格在 4 市场均覆盖全部 5 档 CAPEX 时绘出 fig5；否则安全跳过。"""
    df = pd.read_csv(RESULTS / "m3_sensitivity_summary.csv")
    sub2d = df[(df["year"].astype(str) == "2025") & (df["group"] == "capex_cycles_2d")]
    if len(sub2d) == 0:
        print("Skip fig5: no 2025 capex_cycles_2d data yet.")
        return None
    capex_counts = sub2d.groupby("market")["rep_cost_per_kwh"].nunique()
    if len(capex_counts) < 4 or int(capex_counts.min()) < 5:
        print(f"Skip fig5 for now: capex coverage per market = {capex_counts.to_dict()} (waiting for full 5 CAPEX levels across 4 markets).")
        return None

    # 若后续云端全部跑完重跑，绘出 2×2 CAPEX 敏感性净利与盈亏补贴曲线
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 10.6), dpi=220)
    mkts = [
        ("AEMO_SA1", "A. 澳大利亚南澳 AEMO SA1", "AUD/kWh", "千 AUD"),
        ("AEMO_VIC1", "B. 澳大利亚维多利亚 AEMO VIC1", "AUD/kWh", "千 AUD"),
        ("DE_LU", "C. 德国 DE-LU 日前市场", "EUR/kWh", "千 EUR"),
        ("NL", "D. 荷兰 NL 日前市场", "EUR/kWh", "千 EUR"),
    ]
    for ax, (mkt, title, x_unit, y_unit) in zip(axes.flat, mkts):
        s_m = sub2d[sub2d["market"] == mkt].groupby("rep_cost_per_kwh")[
            ["pidd_full_net", "linear_deg_net", "pidd_full_breakeven_10k"]
        ].mean().sort_index()
        xs = s_m.index.to_numpy()
        ax.plot(xs, s_m["pidd_full_net"] / 1000.0, marker="o", lw=2.2, color="#059669", label="PIDD-Full 平均净利")
        ax.plot(xs, s_m["linear_deg_net"] / 1000.0, marker="s", lw=2.0, color="#2563eb", label="Linear-Deg 平均净利")
        ax.plot(xs, s_m["pidd_full_breakeven_10k"] / 1000.0, marker="^", lw=1.8, linestyle="--", color="#f59e0b", label="含10k运维打平补贴缺口")
        ax.axhline(0.0, color="#111827", lw=1.0, ls=":")
        ax.set_xlabel(f"电芯重置单价 ({x_unit})", fontsize=9.8, fontweight="bold")
        ax.set_ylabel(f"金额 ({y_unit}/年)", fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.8)

    fig.suptitle("图5 跨洲四市场电池重置单价 CAPEX 敏感性与容量补贴盈亏平衡分析（云端网格全量）", fontsize=14.0, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.90, bottom=0.08, hspace=0.32, wspace=0.18)
    out_path = FIGURES / "fig5_m3_sensitivity_and_breakeven.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def main() -> None:
    plot_fig4_exog_demand()
    plot_fig6_bootstrap_ci()
    maybe_plot_fig5_sensitivity()


if __name__ == "__main__":
    main()

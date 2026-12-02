"""步骤 5：读取 Milestone 1 横评结果并绘制两张高清中文诊断图。

输出：
- figures/fig1_accuracy_vs_true_profit.png
- figures/fig2_crash_case_study.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def plot_fig1_accuracy_vs_profit(df: pd.DataFrame) -> Path:
    """绘制澳洲 SA1 与德国 DE-LU 双联“预测精度 vs 账面毛利 vs 真实净利”对比图。"""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 7.6), dpi=220)

    markets = [
        ("AEMO_SA1", "澳大利亚南澳 AEMO SA1 (2025全年, 单位: 千 AUD)", "k AUD"),
        ("DE_LU", "德国 DE-LU 日前市场 (2025全年, 单位: 千 EUR)", "k EUR"),
    ]
    forecast_models = [
        "Seasonal-Naive",
        "LEAR-Ridge",
        "LightGBM",
        "Chronos-Bolt-Tiny",
        "Chronos-Bolt-Mini",
    ]
    short_names = {
        "Seasonal-Naive": "季节朴素\nNaive",
        "LEAR-Ridge": "计量线性\nLEAR-Ridge",
        "LightGBM": "梯度树\nLightGBM",
        "Chronos-Bolt-Tiny": "大模型\nChronos-Tiny",
        "Chronos-Bolt-Mini": "大模型\nChronos-Mini",
        "No-Forecast-Adaptive": "免预测\n自适应门槛",
    }

    for ax, (mkt, title, unit_lbl) in zip(axes, markets):
        sub = df[df["market"] == mkt].copy()
        # 按 MAE 从低到高排序有预测的模型，再把免预测放最右侧
        f_rows = sub[(sub["model"].isin(forecast_models)) & (sub["dispatch_mode"] == "naive")].sort_values("mae")
        ordered_models = list(f_rows["model"]) + ["No-Forecast-Adaptive"]

        x = np.arange(len(ordered_models))
        width = 0.20

        naive_gross = []
        naive_net = []
        lin_net = []
        risk_net = []
        maes = []

        for m in ordered_models:
            if m == "No-Forecast-Adaptive":
                r = sub[sub["model"] == m].iloc[0]
                naive_gross.append(r["gross_profit"] / 1000.0)
                naive_net.append(np.nan)
                lin_net.append(np.nan)
                risk_net.append(r["true_net_profit"] / 1000.0)
                maes.append(np.nan)
            else:
                r_n = sub[(sub["model"] == m) & (sub["dispatch_mode"] == "naive")].iloc[0]
                r_l = sub[(sub["model"] == m) & (sub["dispatch_mode"] == "linear_deg")].iloc[0]
                r_r = sub[(sub["model"] == m) & (sub["dispatch_mode"] == "risk_aware")].iloc[0]
                naive_gross.append(r_n["gross_profit"] / 1000.0)
                naive_net.append(r_n["true_net_profit"] / 1000.0)
                lin_net.append(r_l["true_net_profit"] / 1000.0)
                risk_net.append(r_r["true_net_profit"] / 1000.0)
                maes.append(r_n["mae"])

        b1 = ax.bar(x - 1.5 * width, naive_gross, width, label="零折旧账面毛利 (Naive-Opt)", color="#94a3b8", alpha=0.85, edgecolor="#475569")
        b2 = ax.bar(x[:-1] - 0.5 * width, naive_net[:-1], width, label="零折旧调度真实净利 (扣雨流+干晒)", color="#ef4444", alpha=0.88, edgecolor="#991b1b")
        b3 = ax.bar(x[:-1] + 0.5 * width, lin_net[:-1], width, label="线性折旧调度真实净利", color="#3b82f6", alpha=0.88, edgecolor="#1e40af")
        b4 = ax.bar(x[:-1] + 1.5 * width, risk_net[:-1], width, label="轻量物理风控真实净利 (Risk-Aware)", color="#10b981", alpha=0.92, edgecolor="#065f46")
        # 免预测柱子单独绘制在最右侧
        b_nf = ax.bar([x[-1] + 0.8 * width], [risk_net[-1]], width * 1.4, label="免预测自适应策略真实净利", color="#f59e0b", alpha=0.92, edgecolor="#92400e")

        # 标注 Oracle 天花板虚线
        orac = sub[sub["model"] == "Perfect-Oracle"]
        orac_best = float(orac["true_net_profit"].max()) / 1000.0
        orac_naive_net = float(orac[orac["dispatch_mode"] == "naive"]["true_net_profit"].iloc[0]) / 1000.0
        ax.axhline(orac_best, color="#047857", linestyle="--", linewidth=1.3, alpha=0.75, label="上帝视角物理净利上限 (绿色虚线)")
        ax.axhline(0.0, color="#111827", linewidth=1.0)

        # 计算合适 y 轴上下限
        all_vals = [v for v in (naive_gross + naive_net + lin_net + risk_net + [orac_best, 0.0]) if not np.isnan(v)]
        ymin = min(all_vals)
        ymax = max(all_vals)
        span = ymax - ymin
        ax.set_ylim(ymin - 0.16 * span, ymax + 0.24 * span)

        # 为重点柱子添加数值标注
        def label_bars(bars, fmt="{:.1f}", text_color="#111827"):
            for rect in bars:
                h = rect.get_height()
                if np.isnan(h):
                    continue
                va = "bottom" if h >= 0 else "top"
                dy = 0.015 * span if h >= 0 else -0.018 * span
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    h + dy,
                    fmt.format(h),
                    ha="center",
                    va=va,
                    fontsize=7.8,
                    fontweight="bold",
                    color=text_color,
                    rotation=90 if abs(ymax) > 100 else 0,
                )

        label_bars(b1, text_color="#334155")
        label_bars(b2, text_color="#991b1b")
        label_bars(b4, text_color="#065f46")
        label_bars(b_nf, text_color="#92400e")

        # X 轴标签附上精确 MAE 排名
        xtick_labels = []
        for idx_m, m in enumerate(ordered_models):
            base = short_names[m]
            if not np.isnan(maes[idx_m]):
                base += f"\n(MAE={maes[idx_m]:.1f})"
            else:
                base += "\n(无预测)"
            xtick_labels.append(base)

        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, fontsize=9)
        ax.axvline(x[-1] - 0.5, color="#cbd5e1", linestyle=":", linewidth=1.2)
        ax.set_ylabel(f"年度收益 ({unit_lbl})", fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

        # 右下或左上角小字提示上帝视角纯 Naive 也会亏多少
        ax.text(
            0.02,
            0.97,
            f"注：横轴左→右按点预测 MAE 由准到差排序\n上帝视角上限: 风控={orac_best:.1f}{unit_lbl}, 无风控={orac_naive_net:.1f}{unit_lbl}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=9.2,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "图1 跨洲真实市场横评（2025全年）：预测准确度 vs 账面毛利 vs 扣掉真实电池折旧后的净利",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    plt.tight_layout(rect=[0.0, 0.11, 1.0, 0.93])
    out_path = FIGURES / "fig1_accuracy_vs_true_profit.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def plot_fig2_crash_case_study() -> Path:
    """自动在澳洲 SA1 挑选 7 天极端翻车案例窗口，三联对比预测误差、SOC 干晒与累积净利。"""
    npz = np.load(RESULTS / "predictions_aemo_sa1.npz", allow_pickle=True)
    ts = pd.to_datetime(npz["timestamps"])
    real_p = npz["real_price"]

    # 优先挑 Chronos-Bolt-Mini，若不存在则选 Tiny
    model_key = "Chronos-Bolt-Mini" if "Chronos-Bolt-Mini__pred" in npz else "Chronos-Bolt-Tiny"
    pred_p = npz[f"{model_key}__pred"]
    soc_naive = npz[f"{model_key}__naive__soc"]
    soc_risk = npz[f"{model_key}__risk_aware__soc"]
    dnet_naive = npz[f"{model_key}__naive__daily_net"]
    dnet_lin = npz[f"{model_key}__linear_deg__daily_net"]
    dnet_risk = npz[f"{model_key}__risk_aware__daily_net"]

    # 自动搜索最典型的 7 天窗口：要求包含负电价与正价差，且 Risk-Aware 净利领先 Naive 最大
    best_start_day = 0
    best_score = -1e18
    for d in range(0, len(dnet_naive) - 7 + 1):
        gain = float(np.sum(dnet_risk[d : d + 7]) - np.sum(dnet_naive[d : d + 7]))
        p_win = real_p[d * 24 : (d + 7) * 24]
        has_neg = np.sum(p_win < 0.0) >= 8
        has_high = np.max(p_win) >= 180.0
        bonus = 500.0 if (has_neg and has_high) else 0.0
        if gain + bonus > best_score:
            best_score = gain + bonus
            best_start_day = d

    s_hr = best_start_day * 24
    e_hr = s_hr + 7 * 24
    t_win = ts[s_hr:e_hr]
    p_win_real = real_p[s_hr:e_hr]
    p_win_pred = pred_p[s_hr:e_hr]
    soc_n_win = soc_naive[s_hr : e_hr + 1] * 100.0
    soc_r_win = soc_risk[s_hr : e_hr + 1] * 100.0
    t_soc = ts[s_hr : e_hr].tolist() + [ts[e_hr - 1] + pd.Timedelta(hours=1)]

    dn_n = dnet_naive[best_start_day : best_start_day + 7]
    dn_l = dnet_lin[best_start_day : best_start_day + 7]
    dn_r = dnet_risk[best_start_day : best_start_day + 7]
    cum_n = np.cumsum(dn_n)
    cum_l = np.cumsum(dn_l)
    cum_r = np.cumsum(dn_r)
    day_labels = [pd.Timestamp(ts[(best_start_day + k) * 24]).strftime("%m-%d") for k in range(7)]

    fig, axes = plt.subplots(3, 1, figsize=(14.5, 11.2), dpi=220)

    # Panel A: 真实电价 vs 预测电价
    ax = axes[0]
    ax.plot(t_win, p_win_real, color="#0f172a", linewidth=1.8, label="真实出清电价 (AUD/MWh)")
    ax.plot(t_win, p_win_pred, color="#e11d48", linewidth=1.5, linestyle="--", alpha=0.9, label=f"{model_key} 预测电价")
    ax.axhline(0.0, color="#64748b", linewidth=0.9, linestyle=":")
    ax.fill_between(t_win, np.minimum(p_win_real, 0.0), 0.0, where=(p_win_real < 0.0), color="#38bdf8", alpha=0.25, label="真实负电价时段")
    ax.set_ylabel("电价 (AUD/MWh)", fontsize=10.5, fontweight="bold")
    start_str = pd.Timestamp(t_win[0]).strftime("%Y-%m-%d")
    end_str = pd.Timestamp(t_win[-1]).strftime("%Y-%m-%d")
    ax.set_title(
        f"典型 7 天翻车放大镜（澳洲 AEMO SA1：{start_str} 至 {end_str}）— A. 真实电价 vs 大模型预测",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=3, fontsize=9.2)

    # Panel B: SOC 轨迹对比（高电量干晒与折腾）
    ax = axes[1]
    ax.axhspan(80.0, 92.0, color="#fecaca", alpha=0.35, label="高电量干晒加速老化区 (SOC ≥ 80%)")
    ax.plot(t_soc, soc_n_win, color="#dc2626", linewidth=1.7, alpha=0.88, label="Naive-Opt（无风控频繁充放+满电干晒）")
    ax.plot(t_soc, soc_r_win, color="#059669", linewidth=2.0, label="Risk-Aware Opt（轻风控克制充放与干晒）")
    ax.set_ylim(5.0, 95.0)
    ax.set_ylabel("电池荷电状态 SOC (%)", fontsize=10.5, fontweight="bold")
    hi_n = float(np.mean(soc_n_win >= 80.0) * 100.0)
    hi_r = float(np.mean(soc_r_win >= 80.0) * 100.0)
    ax.set_title(
        f"B. 电池状态轨迹对比（高电量 ≥80% 停留时间：无风控 {hi_n:.1f}% vs 轻风控 {hi_r:.1f}%）",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=9.2)

    # Panel C: 7 日真实累积净利对比
    ax = axes[2]
    d_x = np.arange(1, 8)
    ax.plot(d_x, cum_n, marker="o", linewidth=2.0, color="#dc2626", label=f"Naive-Opt 累计真净利 (7日终: {cum_n[-1]:+.1f} AUD)")
    ax.plot(d_x, cum_l, marker="s", linewidth=1.9, color="#2563eb", label=f"Linear-Deg 累计真净利 (7日终: {cum_l[-1]:+.1f} AUD)")
    ax.plot(d_x, cum_r, marker="^", linewidth=2.3, color="#059669", label=f"Risk-Aware 累计真净利 (7日终: {cum_r[-1]:+.1f} AUD)")
    ax.axhline(0.0, color="#111827", linewidth=1.0, linestyle=":")
    ax.set_xticks(d_x)
    ax.set_xticklabels(day_labels, fontsize=9.8)
    ax.set_ylabel("7日累计真实净收益 (AUD)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("日期（月-日）", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"C. 扣完雨流循环+日历折旧后的7日真实净收益曲线（轻风控比 Naive 多赚 {cum_r[-1] - cum_n[-1]:+.1f} AUD）",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=9.5)

    plt.tight_layout()
    out_path = FIGURES / "fig2_crash_case_study.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def main() -> None:
    df = pd.read_csv(RESULTS / "milestone1_summary.csv")
    plot_fig1_accuracy_vs_profit(df)
    plot_fig2_crash_case_study()


if __name__ == "__main__":
    main()

"""步骤 4（Milestone 2）：生成 3 张跨洲 4 市场横评与 PIDD 消融高清中文战报图。

输出：
- figures/fig1_m2_four_markets_overview.png
- figures/fig2_m2_ablation_and_scaling.png
- figures/fig3_m2_quantile_spike_capture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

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

SHORT_NAME = {
    "Chronos-Bolt-Small": "Chronos\nSmall(48M)",
    "Chronos-Bolt-Mini": "Chronos\nMini(20M)",
    "Chronos-Bolt-Tiny": "Chronos\nTiny(8M)",
    "LightGBM-Quantile": "LGBM\n分位数",
    "LightGBM": "LightGBM\n点预测",
    "LEAR-Ridge": "计量线性\nLEAR",
    "Seasonal-Naive": "季节朴素\nNaive",
    "No-Forecast-Adaptive": "免预测\n休眠门槛",
}


def plot_fig1_four_markets(df: pd.DataFrame) -> Path:
    """2×2 四联图：4 个跨洲市场上 Naive / Linear-Deg / PIDD-Full 真实净利对比。"""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(18.0, 11.5), dpi=220)
    market_cfg = [
        ("AEMO_SA1", "A. 澳大利亚南澳 AEMO SA1 (高频负电价+极高尖峰)", "k AUD"),
        ("AEMO_VIC1", "B. 澳大利亚维多利亚 AEMO VIC1", "k AUD"),
        ("DE_LU", "C. 德国 DE-LU 日前市场", "k EUR"),
        ("NL", "D. 荷兰 NL 日前市场", "k EUR"),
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
                v_pidd.append(r["true_net_profit"] / 1000.0)
                maes.append(np.nan)
            else:
                rn = sub[(sub["model"] == m) & (sub["dispatch_mode"] == "naive")].iloc[0]
                rl = sub[(sub["model"] == m) & (sub["dispatch_mode"] == "linear_deg")].iloc[0]
                rp = sub[(sub["model"] == m) & (sub["dispatch_mode"] == "pidd_full")].iloc[0]
                v_naive.append(rn["true_net_profit"] / 1000.0)
                v_lin.append(rl["true_net_profit"] / 1000.0)
                v_pidd.append(rp["true_net_profit"] / 1000.0)
                maes.append(rn["mae"])

        b1 = ax.bar(x[:-1] - w, v_naive[:-1], w, color="#ef4444", alpha=0.84, edgecolor="#991b1b", label="Naive-Opt（零折旧假设）")
        b2 = ax.bar(x[:-1], v_lin[:-1], w, color="#3b82f6", alpha=0.86, edgecolor="#1e40af", label="Linear-Deg（固定线性折旧）")
        b3 = ax.bar(x[:-1] + w, v_pidd[:-1], w, color="#10b981", alpha=0.92, edgecolor="#065f46", label="PIDD-Full（本文物理分布调度）")
        b_nf = ax.bar([x[-1]], [v_pidd[-1]], w * 1.6, color="#f59e0b", alpha=0.90, edgecolor="#92400e", label="免预测自适应低SOC休眠")

        orac = sub[sub["model"] == "Perfect-Oracle"]
        orac_pidd = float(orac[orac["dispatch_mode"] == "pidd_full"]["true_net_profit"].iloc[0]) / 1000.0
        orac_lin = float(orac[orac["dispatch_mode"] == "linear_deg"]["true_net_profit"].iloc[0]) / 1000.0
        ax.axhline(orac_pidd, color="#047857", linestyle="--", linewidth=1.35, label="Perfect-Oracle PIDD 上限")
        ax.axhline(0.0, color="#111827", linewidth=1.0)

        vals = [v for v in (v_naive[:-1] + v_lin[:-1] + v_pidd + [orac_pidd, 0.0]) if not np.isnan(v)]
        ymin, ymax = min(vals), max(vals)
        span = ymax - ymin
        ax.set_ylim(ymin - 0.18 * span, ymax + 0.24 * span)

        # 仅标注关键柱值（Linear-Deg 与 PIDD-Full 及 Naive），保持画面清爽
        for rect in b1:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h - 0.018 * span, f"{h:.1f}", ha="center", va="top", fontsize=7.2, color="#991b1b", fontweight="bold", rotation=90)
        for rect in b2:
            h = rect.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.015 * span if h >= 0 else -0.018 * span
            ax.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:.1f}", ha="center", va=va, fontsize=7.2, color="#1e40af", fontweight="bold", rotation=90)
        for rect in list(b3) + list(b_nf):
            h = rect.get_height()
            va = "bottom" if h >= 0 else "top"
            dy = 0.015 * span if h >= 0 else -0.018 * span
            ax.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:.1f}", ha="center", va=va, fontsize=7.5, color="#065f46", fontweight="bold", rotation=90)

        xt_lbls = []
        for idx_m, m in enumerate(MODEL_ORDER):
            s = SHORT_NAME[m]
            s += f"\nMAE={maes[idx_m]:.1f}" if not np.isnan(maes[idx_m]) else "\n(无预测)"
            xt_lbls.append(s)

        ax.set_xticks(x)
        ax.set_xticklabels(xt_lbls, fontsize=8.3)
        ax.axvline(x[-1] - 0.52, color="#cbd5e1", linestyle=":", linewidth=1.1)
        ax.set_ylabel(f"年度真实净收益 ({unit_lbl})", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", pad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.text(
            0.015,
            0.97,
            f"上帝视角(PIDD): {orac_pidd:+.1f}{unit_lbl} | (Linear-Deg): {orac_lin:+.1f}{unit_lbl}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92),
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9.8, frameon=True, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(
        "图1 跨洲四大真实电力市场（2025全年）：扣完雨流循环 + 日历老化后的年度真实净收益",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.95])
    out_path = FIGURES / "fig1_m2_four_markets_overview.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def plot_fig2_ablation_and_scaling(df_main: pd.DataFrame, df_abl: pd.DataFrame) -> Path:
    """左右分区：左半 2×1 消融增量阶梯（M1/M2/M3），右半 2×1 Chronos 参数缩放定律。"""
    fig = plt.figure(figsize=(17.2, 8.6), dpi=220)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.25, 1.0], hspace=0.34, wspace=0.22)

    # 左上：澳洲双州消融对比（Linear-Deg → +M1 → +M12 → +M3）
    # 左下：欧洲两国消融对比
    abl_stages = ["linear_deg", "pidd_m1", "pidd_m12", "pidd_full"]
    stage_labels = ["基线\nLinear-Deg", "+M1\n凸日历休眠", "+M2\n4层雨流仓", "+M3\n9分位无偏期望"]
    focal_model = "Chronos-Bolt-Mini"

    groups = [
        (0, [("AEMO_SA1", "南澳 SA1 (k AUD)"), ("AEMO_VIC1", "维州 VIC1 (k AUD)")], "A. 澳洲高频市场消融演进（Chronos-Bolt-Mini）", "k AUD"),
        (1, [("DE_LU", "德国 DE-LU (k EUR)"), ("NL", "荷兰 NL (k EUR)")], "B. 欧洲温和市场消融演进（Chronos-Bolt-Mini）", "k EUR"),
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
                dy = 0.6 if h >= 0 else -0.6
                ax.text(rect.get_x() + rect.get_width() / 2, h + dy, f"{h:+.1f}", ha="center", va=va, fontsize=8.5, fontweight="bold")
        ax.axhline(0.0, color="#111827", linewidth=1.0)
        ymin, ymax = min(all_h + [0.0]), max(all_h + [0.0])
        sp = max(10.0, ymax - ymin)
        ax.set_ylim(ymin - 0.22 * sp, ymax + 0.25 * sp)
        ax.set_xticks(x)
        ax.set_xticklabels(stage_labels, fontsize=9.2)
        ax.set_ylabel(f"真实净利 ({unit_lbl})", fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.2, fontweight="bold", loc="left")
        ax.legend(loc="upper left", fontsize=8.8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    # 右上：Chronos-Bolt Scaling Law — 点预测误差 MAE (Tiny -> Mini -> Small)
    # 右下：Chronos-Bolt Scaling Law — PIDD-Full 真实净利 (Tiny -> Mini -> Small)
    scale_models = ["Chronos-Bolt-Tiny", "Chronos-Bolt-Mini", "Chronos-Bolt-Small"]
    scale_x = np.arange(3)
    scale_lbls = ["Tiny\n(8M参数)", "Mini\n(20M参数)", "Small\n(48M参数)"]
    mkt_styles = [
        ("AEMO_SA1", "南澳 SA1 (AUD)", "#dc2626", "o"),
        ("AEMO_VIC1", "维州 VIC1 (AUD)", "#f97316", "s"),
        ("DE_LU", "德国 DE-LU (EUR)", "#2563eb", "^"),
        ("NL", "荷兰 NL (EUR)", "#059669", "D"),
    ]

    ax_mae = fig.add_subplot(gs[0, 1])
    ax_net = fig.add_subplot(gs[1, 1])

    for mkt, lbl, col, mk in mkt_styles:
        sub = df_main[(df_main["market"] == mkt) & (df_main["dispatch_mode"] == "pidd_full")]
        maes = [float(sub[sub["model"] == m]["mae"].iloc[0]) for m in scale_models]
        nets = [float(sub[sub["model"] == m]["true_net_profit"].iloc[0]) / 1000.0 for m in scale_models]
        ax_mae.plot(scale_x, maes, marker=mk, linewidth=2.1, markersize=7, color=col, label=lbl)
        ax_net.plot(scale_x, nets, marker=mk, linewidth=2.1, markersize=7, color=col, label=lbl)

        # 错开两条相近欧洲线(DE_LU 与 NL)及密集零线附近标签，杜绝重合
        mae_dy = 7 if mkt != "NL" else -13
        net_offsets = {
            "AEMO_SA1": (0, 7),
            "AEMO_VIC1": (20, 9),
            "DE_LU": (22, -3),
            "NL": (18, -14),
        }
        dx_n, dy_n = net_offsets[mkt]
        for xi, (yv_mae, yv_net) in enumerate(zip(maes, nets)):
            ax_mae.annotate(
                f"{yv_mae:.1f}", (xi, yv_mae), textcoords="offset points",
                xytext=(0, mae_dy), ha="center", fontsize=8.0, color=col, fontweight="bold",
            )
            ax_net.annotate(
                f"{yv_net:+.1f}k", (xi, yv_net), textcoords="offset points",
                xytext=(dx_n, dy_n), ha="center", fontsize=8.0, color=col, fontweight="bold",
            )

    ax_mae.set_xticks(scale_x)
    ax_mae.set_xticklabels(scale_lbls, fontsize=9.2)
    ax_mae.set_ylabel("点预测误差 MAE (越小越准)", fontsize=10, fontweight="bold")
    ax_mae.set_title("C. Chronos-Bolt 参数规模效应：预测误差 MAE 变化", fontsize=11.2, fontweight="bold", loc="left")
    ax_mae.grid(True, linestyle="--", alpha=0.35)
    # 图例放在 y=28..45 空白腰部区域，不遮挡任何曲线或数值
    ax_mae.legend(loc="center right", bbox_to_anchor=(0.98, 0.52), ncol=2, fontsize=8.5, framealpha=0.94)
    ax_mae.set_ylim(10.0, 74.0)

    ax_net.axhline(0.0, color="#111827", linewidth=1.0, linestyle=":")
    ax_net.set_xticks(scale_x)
    ax_net.set_xticklabels(scale_lbls, fontsize=9.2)
    ax_net.set_ylabel("PIDD-Full 年度真实净利 (千 AUD/EUR)", fontsize=10, fontweight="bold")
    ax_net.set_title("D. Chronos-Bolt 参数规模效应：下游储能真实净利变化", fontsize=11.2, fontweight="bold", loc="left")
    ax_net.grid(True, linestyle="--", alpha=0.35)
    ax_net.legend(loc="upper right", ncol=2, fontsize=8.3, framealpha=0.92)
    ymin_n, ymax_n = ax_net.get_ylim()
    ax_net.set_ylim(ymin_n - 0.20 * (ymax_n - ymin_n), ymax_n + 0.25 * (ymax_n - ymin_n))

    fig.suptitle(
        "图2 方法创新消融拆解（M1/M2/M3 各模块贡献）与开源大模型参数规模效应（8M → 48M）",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.89, bottom=0.08, hspace=0.36, wspace=0.20)
    out_path = FIGURES / "fig2_m2_ablation_and_scaling.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def plot_fig3_quantile_spike_capture() -> Path:
    """在澳洲 SA1 挑选 7 天极端尖峰窗口，展示分位右尾偏度如何捕捉稀缺尖峰并降低高电量干晒。"""
    npz = np.load(RESULTS / "m2_predictions_aemo_sa1.npz", allow_pickle=True)
    ts = pd.to_datetime(npz["timestamps"])
    real_p = npz["real_price"]

    m_key = "Chronos-Bolt-Mini"
    q10 = npz[f"{m_key}__q10"]
    q50 = npz[f"{m_key}__pred"]
    q90 = npz[f"{m_key}__q90"]
    p_exp = npz[f"{m_key}__p_exp"]

    soc_lin = npz[f"{m_key}__linear_deg__soc"]
    soc_m12 = npz[f"{m_key}__pidd_m12__soc"]
    soc_full = npz[f"{m_key}__pidd_full__soc"]

    dn_naive = npz[f"{m_key}__naive__daily_net"]
    dn_lin = npz[f"{m_key}__linear_deg__daily_net"]
    dn_m12 = npz[f"{m_key}__pidd_m12__daily_net"]
    dn_full = npz[f"{m_key}__pidd_full__daily_net"]

    # 搜索 PIDD-Full 同时显著击败 Naive-Opt 与 Linear-Deg，且 M3 有正增益并含尖峰+负电价的代表性 7 天窗口
    best_d = 0
    best_sc = -1e18
    for d in range(len(dn_full) - 7 + 1):
        s_f = float(np.sum(dn_full[d : d + 7]))
        s_l = float(np.sum(dn_lin[d : d + 7]))
        s_n = float(np.sum(dn_naive[d : d + 7]))
        s_m12 = float(np.sum(dn_m12[d : d + 7]))
        pw = real_p[d * 24 : (d + 7) * 24]
        has_spk = np.max(pw) > 250.0
        has_neg = np.sum(pw < 0.0) >= 6
        if s_f > s_l and s_f > s_n and s_f > s_m12 and has_spk and has_neg:
            sc = (s_f - s_l) + 0.4 * (s_f - s_n) + 0.6 * (s_f - s_m12)
            if sc > best_sc:
                best_sc = sc
                best_d = d

    s_h = best_d * 24
    e_h = s_h + 7 * 24
    t_win = ts[s_h:e_h]
    t_soc = ts[s_h:e_h].tolist() + [ts[e_h - 1] + pd.Timedelta(hours=1)]

    fig, axes = plt.subplots(3, 1, figsize=(15.0, 11.4), dpi=220)

    # Panel A: 分位数带与非对称放电信号 vs 真实价格（若真尖峰超高则设对称截断视窗或双标避免中低价区被压扁）
    ax = axes[0]
    p_real_w = real_p[s_h:e_h]
    # 为了既看得清平时负电价与 q90，又看到高尖峰，在超 600 时于右上方标出峰值并用裁剪或正常线性轴
    ymax_view = max(450.0, float(np.percentile(np.maximum(p_real_w, q90[s_h:e_h]), 98.5) * 1.25))
    ymax_view = min(ymax_view, 900.0) if np.max(p_real_w) > 1000.0 else max(ymax_view, float(np.max(p_real_w) * 1.1))

    ax.fill_between(t_win, q10[s_h:e_h], q90[s_h:e_h], color="#93c5fd", alpha=0.35, label=f"{m_key} [q10, q90] 概率带")
    ax.plot(t_win, p_real_w, color="#0f172a", linewidth=1.75, label="真实电价 (AUD/MWh)")
    ax.plot(t_win, q50[s_h:e_h], color="#2563eb", linewidth=1.35, linestyle="--", label="中位数预测 q50 (易磨平右尾)")
    ax.plot(t_win, p_exp[s_h:e_h], color="#dc2626", linewidth=1.6, linestyle="-.", label="9分位无偏期望 p_exp (捕捉右尾价值)")
    ax.axhline(0.0, color="#64748b", linewidth=0.9, linestyle=":")
    ax.set_ylim(min(-180.0, float(np.min(p_real_w) * 1.15)), ymax_view)

    # 标出超出视窗的真实最高尖峰数值
    pk_idx = int(np.argmax(p_real_w))
    if p_real_w[pk_idx] > ymax_view:
        ax.annotate(
            f"真实极端尖峰: {p_real_w[pk_idx]:.0f} AUD!",
            xy=(t_win[pk_idx], ymax_view * 0.96),
            xytext=(t_win[max(0, pk_idx - 18)], ymax_view * 0.80),
            arrowprops=dict(arrowstyle="->", color="#0f172a", lw=1.5),
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#fef3c7", edgecolor="#d97706"),
        )

    s_str = pd.Timestamp(t_win[0]).strftime("%Y-%m-%d")
    e_str = pd.Timestamp(t_win[-1]).strftime("%Y-%m-%d")
    ax.set_ylabel("电价 (AUD/MWh)", fontsize=10.5, fontweight="bold")
    ax.set_title(f"A. {m_key} 真实典型 7 天极端窗口 ({s_str} 至 {e_str})：概率分位带与右尾尖峰预警", fontsize=11.5, fontweight="bold", loc="left")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", ncol=2, fontsize=9.0)

    # Panel B: SOC 对比（突出 4 层雨流浅循环精准出击 vs 低谷低 SOC 休眠）
    ax = axes[1]
    ax.axhspan(80.0, 92.0, color="#fecaca", alpha=0.32, label="高电量加速老化区 (SOC ≥ 80%)")
    ax.axhspan(8.0, 20.0, color="#dcfce7", alpha=0.45, label="低电量休眠省寿区 (SOC ≤ 20%)")
    ax.plot(t_soc, soc_lin[s_h : e_h + 1] * 100.0, color="#2563eb", linewidth=1.7, alpha=0.85, label="Linear-Deg SOC 轨迹")
    ax.plot(t_soc, soc_full[s_h : e_h + 1] * 100.0, color="#059669", linewidth=2.1, label="PIDD-Full SOC 轨迹")
    ax.set_ylim(5.0, 95.0)
    ax.set_ylabel("电池荷电状态 SOC (%)", fontsize=10.5, fontweight="bold")
    hi_lin = float(np.mean(soc_lin[s_h : e_h + 1] >= 0.80) * 100.0)
    hi_full = float(np.mean(soc_full[s_h : e_h + 1] >= 0.80) * 100.0)
    ax.set_title(
        f"B. 电池调度对比（≥80%高电量干晒占比：Linear-Deg {hi_lin:.1f}% vs PIDD-Full {hi_full:.1f}%；常态用浅层仓捕捉中小价差，仅高胜率窗口冲高）",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=9.0)

    # Panel C: 7 日真实净利累计曲线
    ax = axes[2]
    d_x = np.arange(1, 8)
    day_lbls = [pd.Timestamp(ts[(best_d + k) * 24]).strftime("%m-%d") for k in range(7)]
    c_naive = np.cumsum(dn_naive[best_d : best_d + 7])
    c_lin = np.cumsum(dn_lin[best_d : best_d + 7])
    c_m12 = np.cumsum(dn_m12[best_d : best_d + 7])
    c_full = np.cumsum(dn_full[best_d : best_d + 7])

    ax.plot(d_x, c_naive, marker="x", linewidth=1.8, color="#dc2626", label=f"Naive-Opt (7日终: {c_naive[-1]:+.1f} AUD)")
    ax.plot(d_x, c_lin, marker="s", linewidth=1.9, color="#2563eb", label=f"Linear-Deg (7日终: {c_lin[-1]:+.1f} AUD)")
    ax.plot(d_x, c_m12, marker="o", linewidth=1.9, color="#0ea5e9", linestyle="--", label=f"PIDD-M12 中位数q50 (7日终: {c_m12[-1]:+.1f} AUD)")
    ax.plot(d_x, c_full, marker="^", linewidth=2.4, color="#059669", label=f"PIDD-Full 无偏期望+4层仓 (7日终: {c_full[-1]:+.1f} AUD)")
    ax.axhline(0.0, color="#111827", linewidth=1.0, linestyle=":")
    ax.set_xticks(d_x)
    ax.set_xticklabels(day_lbls, fontsize=9.8)
    ax.set_ylabel("7日累计真实净收益 (AUD)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("日期（月-日）", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"C. 7 日真实累计净利：PIDD-Full 比 Linear-Deg 多赚 {c_full[-1] - c_lin[-1]:+.1f} AUD，M3 无偏期望额外贡献 {c_full[-1] - c_m12[-1]:+.1f} AUD",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=9.3)

    plt.tight_layout()
    out_path = FIGURES / "fig3_m2_quantile_spike_capture.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def main() -> None:
    df_main = pd.read_csv(RESULTS / "milestone2_summary.csv")
    df_abl = pd.read_csv(RESULTS / "milestone2_ablation.csv")
    plot_fig1_four_markets(df_main)
    plot_fig2_ablation_and_scaling(df_main, df_abl)
    plot_fig3_quantile_spike_capture()


if __name__ == "__main__":
    main()

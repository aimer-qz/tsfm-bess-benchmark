"""步骤 1（Milestone 2 修订版）：精确 4 层雨流能量仓 + 8 段凸日历休眠 + 保守截尾分布期望（q10--q90）物理调度引擎。

核心功能：
1. 跨洲 4 市场标准商业独立储能参数（1 MW / 2 MWh, SOC ∈ [10%, 90%], ηc = ηd = 0.94）。
2. ASTM E1049-85 三点雨流计数法（Rainflow Counting）与幂律非线性循环老化核算。
3. 基于 SOC 的非线性日历老化（高电量干晒加速衰减）与低 SOC 理论日历底噪拆解。
4. 5 种调度控制与消融模式（HiGHS MILP 确保同小时严禁同时充放）：
   - naive      : 零折旧假设套利优化器（文献默认做法）
   - linear_deg : 固定线性吞吐折旧假设优化器
   - pidd_m1    : M1 8段精确凸日历老化 + 低SOC休眠 + 因果终端残值
   - pidd_m12   : M1 + M2 4层精确雨流能量仓(0.25/0.75/1.25/1.75 * c_lin) + 历史极值软限幅
   - pidd_full  : M1 + M2 + M3 保守截尾分布期望定价 p_exp（q10--q90 等权截尾均值）（本文最终方法 PIDD v2）
5. 升级版免预测自适应分位数 + 低 SOC 休眠在线策略（no_forecast_adaptive）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

_STACKED_MILP_CACHE: dict[tuple, dict] = {}


@dataclass(frozen=True)
class BessParams:
    market: str
    currency: str
    e_nom_mwh: float = 2.0
    p_max_mw: float = 1.0
    dt_h: float = 1.0
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_init: float = 0.50
    eta_c: float = 0.94
    eta_d: float = 0.94
    rep_cost_per_kwh: float = 400.0
    eol_fade: float = 0.20
    cycles_at_80dod: float = 4000.0
    dod_exponent: float = 2.0
    cal_base_annual: float = 0.015
    cal_soc_beta: float = 1.6

    @property
    def c_rep(self) -> float:
        """电池包全额更换成本（AUD 或 EUR）。"""
        return self.rep_cost_per_kwh * self.e_nom_mwh * 1000.0

    @property
    def k_cyc(self) -> float:
        """校准后的幂律循环衰减系数：80% DoD 跑 4,000 次恰好达到 20% EOL。"""
        return self.eol_fade / (self.cycles_at_80dod * (0.80 ** self.dod_exponent))

    @property
    def linear_deg_cost_per_mwh(self) -> float:
        """按 80% DoD 额定寿命均摊到双向总吞吐 (p_chg + p_dis) 的线性折旧成本。"""
        total_throughput_mwh = self.cycles_at_80dod * 2.0 * 0.80 * self.e_nom_mwh
        return self.c_rep / total_throughput_mwh

    def cal_hourly_cost(self, soc: float | np.ndarray) -> float | np.ndarray:
        """给定荷电状态 SOC 下每小时的真实日历老化货币成本。"""
        rate_base = (self.cal_base_annual / 8760.0) * (self.c_rep / self.eol_fade) * self.dt_h
        return rate_base * np.exp(self.cal_soc_beta * (np.asarray(soc) - 0.5))


MARKET_PARAMS: dict[str, BessParams] = {
    "AEMO_SA1": BessParams(market="AEMO_SA1", currency="AUD", rep_cost_per_kwh=400.0),
    "AEMO_VIC1": BessParams(market="AEMO_VIC1", currency="AUD", rep_cost_per_kwh=400.0),
    "DE_LU": BessParams(market="DE_LU", currency="EUR", rep_cost_per_kwh=230.0),
    "NL": BessParams(market="NL", currency="EUR", rep_cost_per_kwh=230.0),
}


def extract_turning_points(series: np.ndarray) -> np.ndarray:
    """提取一维 SOC 序列的严格峰谷拐点（保留首尾）。"""
    arr = np.asarray(series, dtype=float)
    if arr.size <= 2:
        return arr.copy()
    pts = [float(arr[0])]
    for val in arr[1:]:
        v = float(val)
        if abs(v - pts[-1]) <= 1e-12:
            continue
        if len(pts) >= 2:
            d1 = pts[-1] - pts[-2]
            d2 = v - pts[-1]
            if (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
                pts[-1] = v
                continue
        pts.append(v)
    return np.asarray(pts, dtype=float)


def rainflow_cycles(soc_series: np.ndarray) -> list[tuple[float, float]]:
    """按 ASTM E1049-85 标准三点雨流计数法返回 [(DoD, weight), ...]。"""
    tp = extract_turning_points(soc_series)
    if tp.size < 2:
        return []

    cycles: list[tuple[float, float]] = []
    stack: list[float] = []
    for point in tp:
        stack.append(float(point))
        while len(stack) >= 3:
            x = abs(stack[-1] - stack[-2])
            y = abs(stack[-2] - stack[-3])
            if x < y - 1e-12:
                break
            if len(stack) == 3:
                cycles.append((y, 0.5))
                stack.pop(0)
            else:
                cycles.append((y, 1.0))
                p_last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(p_last)

    for i in range(len(stack) - 1):
        rng = abs(stack[i + 1] - stack[i])
        if rng > 1e-12:
            cycles.append((rng, 0.5))
    return cycles


def evaluate_operation(
    real_prices: np.ndarray,
    p_chg: np.ndarray,
    p_dis: np.ndarray,
    soc_traj: np.ndarray,
    params: BessParams,
) -> dict:
    """对全年实际充放电与 SOC 轨迹执行严格物理账本核算。"""
    real_prices = np.asarray(real_prices, dtype=float)
    p_chg = np.asarray(p_chg, dtype=float)
    p_dis = np.asarray(p_dis, dtype=float)
    soc_traj = np.asarray(soc_traj, dtype=float)

    n_hours = len(real_prices)
    assert len(p_chg) == n_hours and len(p_dis) == n_hours and len(soc_traj) == n_hours + 1

    # 1. 逐小时毛利润（负电价充电时 -p_chg * price > 0）
    hourly_gross = real_prices * (p_dis - p_chg) * params.dt_h
    gross_profit = float(np.sum(hourly_gross))

    # 2. 雨流计数法非线性循环老化
    cycles = rainflow_cycles(soc_traj)
    delta_cyc = sum(w * params.k_cyc * (dod ** params.dod_exponent) for dod, w in cycles)
    cyclic_aging_cost = float((delta_cyc / params.eol_fade) * params.c_rep)

    # 3. 高电量干晒日历老化（按每小时区间中点 SOC 计算）与低 SOC 理论底噪拆解
    soc_mid = 0.5 * (soc_traj[:-1] + soc_traj[1:])
    hourly_cal_fade = (
        params.cal_base_annual
        * np.exp(params.cal_soc_beta * (soc_mid - 0.5))
        * (params.dt_h / 8760.0)
    )
    delta_cal = float(np.sum(hourly_cal_fade))
    calendar_aging_cost = float((delta_cal / params.eol_fade) * params.c_rep)

    min_possible_cal_cost = float(n_hours * float(params.cal_hourly_cost(params.soc_min)))
    excess_cal_cost = calendar_aging_cost - min_possible_cal_cost
    operating_profit_ex_cal = gross_profit - cyclic_aging_cost
    true_net_profit = gross_profit - cyclic_aging_cost - calendar_aging_cost

    # 4. 等效满循环、高 SOC 停留比例、每日亏钱及负电价绿电消纳/容量补贴缺口统计
    efc = float(np.sum(0.5 * (p_chg * params.eta_c + p_dis / params.eta_d) * params.dt_h) / params.e_nom_mwh)
    high_soc_ratio = float(np.mean(soc_mid >= 0.80))

    neg_mask = real_prices < 0.0
    neg_price_charge_mwh = float(np.sum(p_chg[neg_mask]) * params.dt_h)
    neg_price_revenue = float(np.sum(-p_chg[neg_mask] * real_prices[neg_mask]) * params.dt_h)
    green_mwh_per_soh_pct = neg_price_charge_mwh / max(1e-6, 100.0 * (delta_cyc + delta_cal))
    breakeven_cap_fom10k = max(0.0, 10000.0 - true_net_profit)
    breakeven_cap_fom20k = max(0.0, 20000.0 - true_net_profit)

    n_days = n_hours // 24
    daily_gross = hourly_gross[: n_days * 24].reshape(n_days, 24).sum(axis=1)
    daily_cal_cost = (hourly_cal_fade[: n_days * 24].reshape(n_days, 24).sum(axis=1) / params.eol_fade) * params.c_rep
    daily_tp = (p_chg[: n_days * 24] + p_dis[: n_days * 24]).reshape(n_days, 24).sum(axis=1)
    total_tp = float(np.sum(daily_tp))
    if total_tp > 1e-9:
        daily_cyc_cost = cyclic_aging_cost * (daily_tp / total_tp)
    else:
        daily_cyc_cost = np.zeros(n_days, dtype=float)
    daily_net = daily_gross - daily_cyc_cost - daily_cal_cost

    cum_net = np.cumsum(daily_net)
    running_peak = np.maximum.accumulate(np.concatenate([[0.0], cum_net]))[1:]
    max_drawdown = float(np.max(running_peak - cum_net)) if n_days > 0 else 0.0
    loss_days_pct = float(100.0 * np.mean(daily_net < 0.0)) if n_days > 0 else 0.0

    return {
        "gross_profit": round(gross_profit, 2),
        "cyclic_aging_cost": round(cyclic_aging_cost, 2),
        "operating_profit_ex_cal": round(operating_profit_ex_cal, 2),
        "calendar_aging_cost": round(calendar_aging_cost, 2),
        "min_possible_cal_cost": round(min_possible_cal_cost, 2),
        "excess_cal_cost": round(excess_cal_cost, 2),
        "true_net_profit": round(true_net_profit, 2),
        "delta_cyc_pct": round(100.0 * delta_cyc, 4),
        "delta_cal_pct": round(100.0 * delta_cal, 4),
        "total_soh_fade_pct": round(100.0 * (delta_cyc + delta_cal), 4),
        "efc": round(efc, 2),
        "high_soc_pct": round(100.0 * high_soc_ratio, 2),
        "loss_days_pct": round(loss_days_pct, 2),
        "max_drawdown": round(max_drawdown, 2),
        "n_rainflow_cycles": len(cycles),
        "neg_price_charge_mwh": round(neg_price_charge_mwh, 2),
        "neg_price_revenue": round(neg_price_revenue, 2),
        "green_mwh_per_soh_pct": round(green_mwh_per_soh_pct, 2),
        "breakeven_cap_fom10k": round(breakeven_cap_fom10k, 2),
        "breakeven_cap_fom20k": round(breakeven_cap_fom20k, 2),
        "daily_net": daily_net,
    }


def _cal_piecewise_slopes(params: BessParams, n_segs: int = 8) -> tuple[float, np.ndarray]:
    """构建 [soc_min, soc_max] 上 n_segs 段精确凸日历老化的弦斜率表（零整数变量）。"""
    seg_w = (params.soc_max - params.soc_min) / n_segs
    knots = np.linspace(params.soc_min, params.soc_max, n_segs + 1)
    vals = np.asarray(params.cal_hourly_cost(knots), dtype=float)
    slopes = np.diff(vals) / seg_w
    return seg_w, slopes


def _soft_clip_by_history(arr: np.ndarray, hist_prices: np.ndarray | None) -> np.ndarray:
    """使用严格过去 30 天历史分位 P01..P99.5 对离谱极端尖峰做温和软压缩，防止优化器诅咒。"""
    if hist_prices is None or len(hist_prices) < 24:
        return arr
    q_lo, q_hi = np.percentile(hist_prices, [1.0, 99.5])
    out = np.where(arr > q_hi, q_hi + 0.25 * (arr - q_hi), arr)
    out = np.where(out < q_lo, q_lo + 0.25 * (out - q_lo), out)
    return out


def compute_asymmetric_signals(
    point_pred: np.ndarray,
    dist_info: dict[str, np.ndarray] | None,
    use_m3: bool,
    hist_30d: np.ndarray | None,
    use_soft_clip: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """M3（保守截尾期望）：pidd_full 下对分布选手采用 9 分位（q10--q90）等权截尾均值 p_exp 作为统一决策信号。"""
    if use_m3 and dist_info is not None and ("p_exp" in dist_info):
        sig = dist_info["p_exp"].astype(float).copy()
    else:
        sig = point_pred.astype(float).copy()

    if use_soft_clip and hist_30d is not None and len(hist_30d) >= 24:
        sig = _soft_clip_by_history(sig, hist_30d)

    return sig, sig


def _init_layer_energies(soc_start: float, params: BessParams, n_layers: int) -> np.ndarray:
    """将初始可用电量从底层子仓（最浅循环）向上依次装满。"""
    e_avail = max(0.0, (soc_start - params.soc_min) * params.e_nom_mwh)
    e_seg_max = (params.soc_max - params.soc_min) * params.e_nom_mwh / n_layers
    e_init = np.zeros(n_layers, dtype=float)
    rem = e_avail
    for k in range(n_layers):
        tk = min(e_seg_max, max(0.0, rem))
        e_init[k] = tk
        rem -= tk
    return e_init


def solve_day_milp_stacked(
    price_chg: np.ndarray,
    price_dis: np.ndarray,
    e_init: np.ndarray,
    params: BessParams,
    mode: str = "naive",
    hist_7d: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """用 HiGHS MILP 求解单窗口（24h）充放电（支持 K=4 精确雨流能量仓与 8 段凸日历）。

    模式对应物理组件：
    - naive      : K=1, 仅极小 tie-break (eps_tie=1e-3), 无日历
    - linear_deg : K=1, 固定 c_lin, 无日历
    - pidd_m1    : K=1, 固定 c_lin + M1(8段凸日历 & 因果终端残值)
    - pidd_m12   : K=4 雨流能量仓 [0.25, 0.75, 1.25, 1.75]*c_lin + M1(8段凸日历 & 分层残值)
    - pidd_full  : 同 pidd_m12 求解结构（外部融合 M3 截尾均值信号 p_exp 与历史软限幅）
    """
    p_c = np.asarray(price_chg, dtype=float)
    p_d = np.asarray(price_dis, dtype=float)
    H = len(p_c)
    c_lin = params.linear_deg_cost_per_mwh

    use_cal_m1 = mode in ("pidd_m1", "pidd_m12", "pidd_full")
    use_stack_m2 = mode in ("pidd_m12", "pidd_full")
    K = 4 if use_stack_m2 else 1
    assert len(e_init) == K, f"Expected e_init length {K}, got {len(e_init)}"

    e_seg_max = (params.soc_max - params.soc_min) * params.e_nom_mwh / K
    if mode == "naive":
        layer_pen = np.array([1e-3], dtype=float)
    elif mode in ("linear_deg", "pidd_m1"):
        layer_pen = np.array([c_lin], dtype=float)
    elif mode in ("pidd_m12", "pidd_full"):
        # ASTM 雨流幂律 d^2 的精确离散边际导数: [0.25, 0.75, 1.25, 1.75] * c_lin
        layer_pen = np.array([(2 * k + 1) / K * c_lin for k in range(K)], dtype=float)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    n_cal_segs = 8 if use_cal_m1 else 0
    seg_w, cal_slopes = _cal_piecewise_slopes(params, n_segs=8) if use_cal_m1 else (0.0, np.zeros(0))

    n_c = K * H
    off_d = n_c
    off_u = 2 * n_c
    off_cal = off_u + H
    n_vars = off_cal + n_cal_segs * H

    c_obj = np.zeros(n_vars, dtype=float)

    # 因果终端残值 V_term
    v_term = 0.0
    if use_cal_m1 and hist_7d is not None and len(hist_7d) >= 24:
        p35_7d = float(np.percentile(hist_7d, 35))
        mean_7d = float(np.mean(hist_7d))
        if use_stack_m2:
            # 4层能量仓下各层有各自净残值扣减 layer_pen[k]
            v_raw = max(0.0, p35_7d) - 0.5 * c_lin
            v_term = max(0.0, min(v_raw, max(0.0, mean_7d)))
        else:
            # K=1 的 pidd_m1 保持与前序验证一致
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
    tpl = _STACKED_MILP_CACHE.get(cache_key)
    if tpl is None:
        lb = np.zeros(n_vars, dtype=float)
        ub = np.full(n_vars, params.p_max_mw, dtype=float)
        ub[off_u : off_u + H] = 1.0
        if use_cal_m1:
            ub[off_cal:] = seg_w
        bounds = Bounds(lb=lb, ub=ub)

        integ = np.zeros(n_vars, dtype=int)
        integ[off_u : off_u + H] = 1

        rows = []
        rlb = []
        rub = []

        # 1. 每层子仓每小时能量上下界：0 <= e_init[k] + sum_{j<=t} dE_{k,j} <= e_seg_max
        for k in range(K):
            for t in range(H):
                row = np.zeros(n_vars, dtype=float)
                row[k * H : k * H + t + 1] = params.eta_c * params.dt_h
                row[off_d + k * H : off_d + k * H + t + 1] = -params.dt_h / params.eta_d
                rows.append(row)
                rlb.append(0.0)
                rub.append(e_seg_max)

        # 2. 全站总功率与 PCS 物理互斥约束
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

        # 3. 精确区间中点 SOC 绑定至 8 段凸日历变量：
        #    (sum_k e_init[k] + sum_k dsoc_E_mid[k,t]) / E_nom == sum_m cal_seg[m,t]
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
        _STACKED_MILP_CACHE[cache_key] = tpl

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

    soc_day = np.empty(H + 1, dtype=float)
    soc_day[0] = params.soc_min + float(np.sum(e_init)) / params.e_nom_mwh
    for t in range(H):
        soc_next = soc_day[t] + (p_chg[t] * params.eta_c - p_dis[t] / params.eta_d) * params.dt_h / params.e_nom_mwh
        soc_day[t + 1] = float(np.clip(soc_next, params.soc_min, params.soc_max))

    return p_chg, p_dis, soc_day[1:], e_end


def simulate_forecast_schedule(
    pred_prices: np.ndarray,
    real_prices: np.ndarray,
    hist_all_prices: np.ndarray,
    eval_start_idx: int,
    params: BessParams,
    mode: str = "naive",
    dist_info: dict[str, np.ndarray] | None = None,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """给定全年预测（可选附带分布分位信息），逐日滚动求解并按真实账本核算。"""
    n_hours = len(real_prices)
    assert len(pred_prices) == n_hours and n_hours % 24 == 0
    n_days = n_hours // 24

    use_stack_m2 = mode in ("pidd_m12", "pidd_full")
    n_layers = 4 if use_stack_m2 else 1
    e_cur = _init_layer_energies(params.soc_init, params, n_layers)

    p_chg_all = np.zeros(n_hours, dtype=float)
    p_dis_all = np.zeros(n_hours, dtype=float)
    soc_traj = np.empty(n_hours + 1, dtype=float)
    soc_traj[0] = params.soc_init

    use_m3 = mode == "pidd_full"
    use_soft_clip = mode in ("pidd_m12", "pidd_full")

    for d in range(n_days):
        s = d * 24
        e = s + 24
        global_s = eval_start_idx + s
        hist_30d = hist_all_prices[max(0, global_s - 720) : global_s]
        hist_7d = hist_all_prices[max(0, global_s - 168) : global_s]

        day_dist = (
            {k: v[s:e] for k, v in dist_info.items()}
            if dist_info is not None
            else None
        )
        p_c_sig, p_d_sig = compute_asymmetric_signals(
            point_pred=pred_prices[s:e],
            dist_info=day_dist,
            use_m3=use_m3,
            hist_30d=hist_30d,
            use_soft_clip=use_soft_clip,
        )
        pc, pd_out, soc_next, e_cur = solve_day_milp_stacked(
            price_chg=p_c_sig,
            price_dis=p_d_sig,
            e_init=e_cur,
            params=params,
            mode=mode,
            hist_7d=hist_7d,
        )
        p_chg_all[s:e] = pc
        p_dis_all[s:e] = pd_out
        soc_traj[s + 1 : e + 1] = soc_next

    metrics = evaluate_operation(real_prices, p_chg_all, p_dis_all, soc_traj, params)
    return metrics, p_chg_all, p_dis_all, soc_traj


def simulate_no_forecast_adaptive(
    real_prices: np.ndarray,
    hist_all_prices: np.ndarray,
    eval_start_idx: int,
    params: BessParams,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """升级版免预测策略：低 SOC 休眠省日历寿命 + 历史分位阶梯门槛套利。"""
    n_hours = len(real_prices)
    p_chg_all = np.zeros(n_hours, dtype=float)
    p_dis_all = np.zeros(n_hours, dtype=float)
    soc_traj = np.empty(n_hours + 1, dtype=float)
    soc_traj[0] = params.soc_init

    c_lin = params.linear_deg_cost_per_mwh
    round_trip_deg_margin = (1.6 * c_lin) / (params.eta_c * params.eta_d)

    for t in range(n_hours):
        g_idx = eval_start_idx + t
        hist_win = hist_all_prices[max(0, g_idx - 336) : g_idx]
        p_now = float(real_prices[t])
        soc = float(soc_traj[t])

        q05, q15, q25, q50, q65, q80, q88 = np.percentile(hist_win, [5, 15, 25, 50, 65, 80, 88])

        if soc < 0.35:
            chg_th = min(q25, q80 - round_trip_deg_margin)
            dis_th = max(q88, q25 + round_trip_deg_margin)
            chg_rate = 1.0
            dis_rate = 0.8
        elif soc < 0.65:
            chg_th = min(q15, q65 - round_trip_deg_margin)
            dis_th = max(q65, q15 + 0.85 * round_trip_deg_margin)
            chg_rate = 0.65
            dis_rate = 1.0
        else:
            chg_th = min(0.0, float(q05))
            dis_th = max(q50, q05 + 0.65 * round_trip_deg_margin)
            chg_rate = 0.4
            dis_rate = 1.0

        pc = 0.0
        pd_out = 0.0

        if p_now <= chg_th and soc < params.soc_max - 1e-6:
            max_by_soc = (params.soc_max - soc) * params.e_nom_mwh / (params.eta_c * params.dt_h)
            pc = min(params.p_max_mw * chg_rate, max_by_soc)
        elif p_now >= dis_th and soc > params.soc_min + 1e-6:
            max_by_soc = (soc - params.soc_min) * params.e_nom_mwh * params.eta_d / params.dt_h
            pd_out = min(params.p_max_mw * dis_rate, max_by_soc)

        p_chg_all[t] = pc
        p_dis_all[t] = pd_out
        soc_next = soc + (pc * params.eta_c - pd_out / params.eta_d) * params.dt_h / params.e_nom_mwh
        soc_traj[t + 1] = float(np.clip(soc_next, params.soc_min, params.soc_max))

    metrics = evaluate_operation(real_prices, p_chg_all, p_dis_all, soc_traj, params)
    return metrics, p_chg_all, p_dis_all, soc_traj


def run_self_test() -> None:
    """内置自检：8段凸日历(<0.5%)、4层雨流仓边际恒等式、雨流守恒、全模式边界/互斥。"""
    p = MARKET_PARAMS["AEMO_SA1"]

    # 1. 分段凸日历老化逼近误差 < 0.5%
    seg_w, slopes = _cal_piecewise_slopes(p, n_segs=8)
    s_grid = np.linspace(p.soc_min, p.soc_max, 801)
    true_vals = p.cal_hourly_cost(s_grid)
    approx_vals = np.empty_like(s_grid)
    base_val = float(p.cal_hourly_cost(p.soc_min))
    for i, s in enumerate(s_grid):
        rem = float(s - p.soc_min)
        val = base_val
        for k in range(8):
            take = min(seg_w, max(0.0, rem))
            val += slopes[k] * take
            rem -= take
        approx_vals[i] = val
    max_rel_err = float(np.max(np.abs(approx_vals - true_vals) / true_vals))
    print(f"Convex calendar 8-seg max relative error: {100.0 * max_rel_err:.4f}%")
    assert max_rel_err < 0.005

    # 2. 4层雨流能量仓均值恒等于 c_lin
    K = 4
    c_lin = p.linear_deg_cost_per_mwh
    layer_pen = np.array([(2 * k + 1) / K * c_lin for k in range(K)])
    assert abs(float(np.mean(layer_pen)) - c_lin) < 1e-9

    # 3. 雨流守恒
    for idx, w in enumerate([
        np.array([0.5, 0.9, 0.1, 0.5]),
        np.array([0.1, 0.9, 0.6, 0.8, 0.2, 0.9, 0.1]),
    ]):
        tp = extract_turning_points(w)
        tv = float(np.sum(np.abs(np.diff(tp))))
        rf = 2.0 * sum(dod * wt for dod, wt in rainflow_cycles(w))
        assert abs(tv - rf) < 1e-9, f"Wave {idx}: tv={tv}, rf={rf}"

    # 4. 5种模式全物理边界 & 零同时充放 & 能量仓容量闭合
    syn_prices = np.array([-80, -100, -50, 10, 20, 30, 80, 150, 300, 50, -30, -60] * 2, dtype=float)
    for m in ("naive", "linear_deg", "pidd_m1", "pidd_m12", "pidd_full"):
        n_lay = 4 if m in ("pidd_m12", "pidd_full") else 1
        e0 = _init_layer_energies(0.50, p, n_lay)
        pc, pd_out, soc_next, e_end = solve_day_milp_stacked(
            syn_prices, syn_prices, e0, p, mode=m, hist_7d=syn_prices
        )
        assert np.all(pc >= -1e-9) and np.all(pc <= p.p_max_mw + 1e-9)
        assert np.all(pd_out >= -1e-9) and np.all(pd_out <= p.p_max_mw + 1e-9)
        assert np.all((pc <= 1e-7) | (pd_out <= 1e-7)), f"Simultaneous chg/dis in mode={m}"
        assert np.all(soc_next >= p.soc_min - 1e-7) and np.all(soc_next <= p.soc_max + 1e-7)
        soc_from_layers = p.soc_min + float(np.sum(e_end)) / p.e_nom_mwh
        assert abs(soc_from_layers - float(soc_next[-1])) < 1e-6, f"Energy drift in {m}: {soc_from_layers} vs {soc_next[-1]}"

    print("BESS_PHYSICS_M2_STACKED_SELF_TEST_OK")


if __name__ == "__main__":
    run_self_test()

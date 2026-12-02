"""打包跨洲 4 市场 2024-2025 真实电价与 2025 预测轨迹至 auto-math-cluster 轻量数据包。"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

BENCH_ROOT = Path(__file__).resolve().parents[1]
CLUSTER_ROOT = Path(r"D:\AntigravityWorkspace\auto-math-cluster")
OUT_PACK = CLUSTER_ROOT / "data" / "bess_paper_pack.zlib"

MARKETS = [
    ("AEMO_SA1", "aemo_sa1_hourly_2024_2025.csv", "m2_predictions_aemo_sa1.npz", "AUD", 400.0),
    ("AEMO_VIC1", "aemo_vic1_hourly_2024_2025.csv", "m2_predictions_aemo_vic1.npz", "AUD", 400.0),
    ("DE_LU", "de_lu_hourly_2024_2025.csv", "m2_predictions_de_lu.npz", "EUR", 230.0),
    ("NL", "nl_hourly_2024_2025.csv", "m2_predictions_nl.npz", "EUR", 230.0),
]

CORE_MODELS = [
    ("Perfect-Oracle", False),
    ("Seasonal-Naive", False),
    ("LEAR-Ridge", False),
    ("LightGBM-Quantile", True),
    ("Chronos-Bolt-Tiny", True),
    ("Chronos-Bolt-Mini", True),
    ("Chronos-Bolt-Small", True),
]


def print_cluster_progress() -> None:
    cfg = json.loads((CLUSTER_ROOT / "tasks.json").read_text(encoding="utf-8"))
    print("=== 云端集群 enabled 任务分片完成情况 ===")
    for t in cfg.get("tasks", []):
        if not t.get("enabled", False):
            continue
        tid = t["id"]
        res_dir = CLUSTER_ROOT / "results" / tid
        done = len(list(res_dir.glob("shard_*.json"))) if res_dir.exists() else 0
        total = int(t["num_shards"])
        tag = "[DONE]" if done >= total else "[OPEN]"
        print(f"  {tag} {t['track']:22s} | {tid:40s} | {done:4d}/{total:4d}")


def _quantize_100(arr: np.ndarray) -> list[int]:
    return [int(round(float(x) * 100.0)) for x in arr]


def main() -> None:
    print_cluster_progress()

    pack: dict = {
        "schema_version": 1,
        "scale_divisor": 100.0,
        "eval_start_idx": 8784,
        "n_total_hours": 17544,
        "n_eval_hours": 8760,
        "markets": {},
    }

    originals: dict = {}

    for mkt, csv_name, npz_name, currency, rep_cost in MARKETS:
        csv_path = BENCH_ROOT / "data" / "processed" / csv_name
        npz_path = BENCH_ROOT / "results" / npz_name
        df = pd.read_csv(csv_path)
        assert len(df) == 17544, f"{mkt} expected 17544 rows, got {len(df)}"
        ts_0 = str(df["timestamp"].iloc[0])
        ts_eval = str(df["timestamp"].iloc[8784])
        ts_end = str(df["timestamp"].iloc[-1])
        assert ts_0.startswith("2024-01-01 00:00:00"), f"{mkt} ts_0={ts_0}"
        assert ts_eval.startswith("2025-01-01 00:00:00"), f"{mkt} ts_eval={ts_eval}"
        assert ts_end.startswith("2025-12-31 23:00:00"), f"{mkt} ts_end={ts_end}"

        prices_full = df["price"].to_numpy(dtype=float)
        assert not np.any(np.isnan(prices_full)), f"{mkt} contains NaN"

        originals[mkt] = {"price_2024_2025": prices_full, "models": {}}

        preds_dict: dict = {}
        with np.load(npz_path, allow_pickle=True) as npz:
            real_2025_npz = npz["real_price"].astype(float)
            assert len(real_2025_npz) == 8760
            assert np.max(np.abs(real_2025_npz - prices_full[8784:])) < 1e-6

            for m_name, has_dist in CORE_MODELS:
                if m_name == "Perfect-Oracle":
                    preds_dict[m_name] = {"pred_ref": "real_2025"}
                    originals[mkt]["models"][m_name] = {"pred": prices_full[8784:]}
                    continue

                p_arr = npz[f"{m_name}__pred"].astype(float)
                assert len(p_arr) == 8760 and not np.any(np.isnan(p_arr))
                entry: dict = {"pred_c": _quantize_100(p_arr)}
                originals[mkt]["models"][m_name] = {"pred": p_arr}
                if has_dist:
                    pe_arr = npz[f"{m_name}__p_exp"].astype(float)
                    assert len(pe_arr) == 8760 and not np.any(np.isnan(pe_arr))
                    entry["p_exp_c"] = _quantize_100(pe_arr)
                    originals[mkt]["models"][m_name]["p_exp"] = pe_arr
                preds_dict[m_name] = entry

        pack["markets"][mkt] = {
            "currency": currency,
            "default_rep_cost_per_kwh": rep_cost,
            "ts_start": ts_0,
            "ts_eval_start": ts_eval,
            "ts_end": ts_end,
            "price_2024_2025_c": _quantize_100(prices_full),
            "preds": preds_dict,
        }

    OUT_PACK.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = json.dumps(pack, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    comp_bytes = zlib.compress(raw_bytes, level=9)
    OUT_PACK.write_bytes(comp_bytes)

    size_kb = len(comp_bytes) / 1024.0
    print(f"\n=== 打包完成 ===")
    print(f"JSON 原始大小: {len(raw_bytes) / 1024.0:.1f} KB")
    print(f"Zlib 压缩后大小: {size_kb:.1f} KB -> {OUT_PACK}")
    assert len(comp_bytes) < 3 * 1024 * 1024, "压缩包超过 3 MB 限制！"

    # 立即回读校验
    loaded = json.loads(zlib.decompress(OUT_PACK.read_bytes()).decode("utf-8"))
    div = float(loaded["scale_divisor"])
    max_err = 0.0
    for mkt, _, _, _, _ in MARKETS:
        mobj = loaded["markets"][mkt]
        p_rec = [v / div for v in mobj["price_2024_2025_c"]]
        assert len(p_rec) == 17544
        err_p = float(np.max(np.abs(np.array(p_rec) - originals[mkt]["price_2024_2025"])))
        max_err = max(max_err, err_p)
        assert err_p <= 0.01

        for m_name, has_dist in CORE_MODELS:
            entry = mobj["preds"][m_name]
            if m_name == "Perfect-Oracle":
                assert entry["pred_ref"] == "real_2025"
                rec_pred = p_rec[8784:]
            else:
                rec_pred = [v / div for v in entry["pred_c"]]
            assert len(rec_pred) == 8760
            err_m = float(np.max(np.abs(np.array(rec_pred) - originals[mkt]["models"][m_name]["pred"])))
            max_err = max(max_err, err_m)
            assert err_m <= 0.01
            if has_dist:
                rec_pe = [v / div for v in entry["p_exp_c"]]
                assert len(rec_pe) == 8760
                err_pe = float(np.max(np.abs(np.array(rec_pe) - originals[mkt]["models"][m_name]["p_exp"])))
                max_err = max(max_err, err_pe)
                assert err_pe <= 0.01

    print(f"回读校验通过：4 市场 × (17,544h 真实价 + 7 模型 8,760h 预测) 长度一致，最大量化误差 = {max_err:.6f} (<= 0.01)")


if __name__ == "__main__":
    main()

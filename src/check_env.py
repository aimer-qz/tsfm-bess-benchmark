"""步骤 1 环境与 GPU / Chronos-Bolt 自检脚本。"""

import importlib
import sys
import torch


def main() -> None:
    print("Python:", sys.version)
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 PyTorch 环境。")
    print("GPU:", torch.cuda.get_device_name(0))

    for mod_name in ["lightgbm", "pandas", "matplotlib", "scipy", "sklearn", "chronos"]:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", "unknown")
        print(f"  {mod_name}: {ver}")

    from chronos import BaseChronosPipeline

    print("Loading amazon/chronos-bolt-tiny onto GPU...")
    pipe = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-tiny",
        device_map="cuda",
        dtype=torch.float32,
    )
    ctx = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=torch.float32)
    q, mean = pipe.predict_quantiles(
        inputs=[ctx],
        prediction_length=24,
        quantile_levels=[0.1, 0.5, 0.9],
    )
    print("Quantiles shape:", tuple(q.shape), "Mean shape:", tuple(mean.shape))
    print("ENV_SELF_CHECK_OK")


if __name__ == "__main__":
    main()

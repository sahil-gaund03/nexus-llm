"""Lightweight environment and configuration sanity check for NEXUS-LLM."""

import platform
import sys
from pathlib import Path

import datasets
import numpy as np
import tokenizers
import torch
import yaml

from nexus.config import load_model_config, load_training_config


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    print(f"torch: {torch.__version__} | cuda_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    print(
        f"tokenizers: {tokenizers.__version__} | "
        f"datasets: {datasets.__version__} | "
        f"numpy: {np.__version__} | "
        f"pyyaml: {yaml.__version__}"
    )

    configs_dir = repo_root / "configs"
    for cfg_path in sorted(configs_dir.glob("model_*.yaml")):
        cfg = load_model_config(cfg_path)
        print(
            f"Validated {cfg_path.name}: {cfg.name} "
            f"(L={cfg.n_layers}, H={cfg.n_heads}, D={cfg.d_model}, V={cfg.vocab_size})"
        )
    for cfg_path in sorted(configs_dir.glob("training_*.yaml")):
        cfg = load_training_config(cfg_path)
        print(f"Validated {cfg_path.name}: {cfg.run_name} (status={cfg.status})")


if __name__ == "__main__":
    main()

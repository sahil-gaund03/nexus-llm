"""Measure exact parameter counts of a NEXUS-LLM model configuration."""

import argparse
from pathlib import Path

from nexus.model.config import load_model_config
from nexus.model.transformer import NexusTransformer


def summarize_parameters(config_path: str | Path) -> dict[str, int]:
    """Instantiate model from YAML config and return exact parameter breakdown."""
    cfg = load_model_config(config_path)
    model = NexusTransformer(cfg)

    seen: set[int] = set()
    breakdown = {
        "embeddings": 0,
        "blocks": 0,
        "ln_final": 0,
        "lm_head_untied": 0,
        "total_unique": 0,
    }
    for name, param in model.named_parameters():
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        n = param.numel()
        breakdown["total_unique"] += n
        if name.startswith("embeddings."):
            breakdown["embeddings"] += n
        elif name.startswith("blocks."):
            breakdown["blocks"] += n
        elif name.startswith("ln_final."):
            breakdown["ln_final"] += n
        elif name.startswith("lm_head."):
            breakdown["lm_head_untied"] += n
    return breakdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Count parameters for NEXUS-LLM config.")
    parser.add_argument("--config", default="configs/model_nexus_5m.yaml")
    args = parser.parse_args()

    cfg = load_model_config(args.config)
    counts = summarize_parameters(args.config)
    print(f"Model: {cfg.name} (weight_tying={cfg.weight_tying})")
    for k, v in counts.items():
        print(f"  {k}: {v:,}")


if __name__ == "__main__":
    main()

"""JSONL metrics logging and throughput helpers for NEXUS-LLM."""

import json
from pathlib import Path
from typing import Any

import torch


class MetricsLogger:
    """Appends structured JSON metric records line-by-line for crash-safe logging."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def peak_cuda_memory_mb() -> float | None:
    """Return peak CUDA memory allocated in MiB if CUDA is active, else None."""
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    return None

"""Memory-mapped PyTorch Dataset over sequential uint16 token shards."""

from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ShardedTokenDataset(Dataset):
    """Serves fixed-length (input_ids, target_ids) causal LM windows from .bin shards.

    Each window reads `context_length + 1` contiguous tokens so `input_ids` has shape
    `(context_length,)` and `target_ids` is shifted by +1 with shape `(context_length,)`.
    """

    def __init__(self, shard_paths: list[str | Path], context_length: int) -> None:
        if context_length <= 0:
            raise ValueError(f"context_length must be positive, got {context_length}")
        if not shard_paths:
            raise ValueError("shard_paths must be non-empty")

        self.context_length = context_length
        self.shard_paths = [Path(p) for p in shard_paths]
        self._mmaps: list[np.memmap] = []
        self._shard_windows: list[int] = []
        self._cumulative_windows: list[int] = []

        running = 0
        window_span = context_length + 1
        for path in self.shard_paths:
            mm = np.memmap(path, dtype=np.uint16, mode="r")
            self._mmaps.append(mm)
            # Non-overlapping windows per shard ensure fast deterministic indexing.
            n_win = max(0, (int(mm.size) - 1) // context_length)
            if int(mm.size) < window_span:
                n_win = 0
            self._shard_windows.append(n_win)
            running += n_win
            self._cumulative_windows.append(running)

        self.total_tokens = sum(int(mm.size) for mm in self._mmaps)
        self.total_windows = running

    def __len__(self) -> int:
        return self.total_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.total_windows:
            raise IndexError(f"Window index {idx} out of range [0, {self.total_windows})")

        shard_idx = bisect_right(self._cumulative_windows, idx)
        prev_cum = self._cumulative_windows[shard_idx - 1] if shard_idx > 0 else 0
        local_idx = idx - prev_cum
        start = local_idx * self.context_length
        end = start + self.context_length + 1

        chunk = np.asarray(self._mmaps[shard_idx][start:end], dtype=np.int64)
        tensor = torch.from_numpy(chunk)
        return tensor[:-1], tensor[1:]

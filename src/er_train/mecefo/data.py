"""Replayable token sources for the dense causal language model."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from .application import BatchRequest


@dataclass
class TokenBatches:
    """Address records by logical sample number, independent of worker placement."""

    path: Path | None
    vocab: int
    seed: int

    @cached_property
    def records(self):
        return np.load(self.path, mmap_mode="r", allow_pickle=False)

    def validate(self, length: int, count: int):
        if self.path is None:
            return
        data = self.records
        if not isinstance(data, np.ndarray) or data.ndim != 2 or data.dtype.kind not in "iu":
            raise ValueError("Expected a two-dimensional integer .npy token array")
        if data.shape[1] != length or data.shape[0] < count:
            raise ValueError(f"Expected at least {count} rows of {length} tokens, got {data.shape}")
        # Each spawned worker opens its own mapping. Never pickle the corpus.
        del self.records

    def __call__(self, request: BatchRequest):
        import torch

        count = request.micro_batch * request.microbatches
        start = request.first_sample
        if self.path is None:
            # A replan can repartition this batch. Each row must be independent
            # of both the worker that reads it and the enclosing request size.
            block = np.empty((count, request.length), dtype=np.int64)
            for index, row in enumerate(block, start):
                rng = np.random.default_rng([self.seed, index])
                row[:] = rng.integers(0, self.vocab, request.length, dtype=np.int64)
        else:
            block = self.records[start : start + count]
            if block.shape != (count, request.length):
                raise ValueError(f"Incomplete token block at sample {start}")
            if block.min() < 0 or block.max() >= self.vocab:
                raise ValueError(f"Token outside the model vocabulary at block {start}")
        ids = torch.from_numpy(np.array(block, dtype=np.int64, copy=True))
        return [
            {"input_ids": batch, "labels": batch}
            for batch in ids.reshape(request.microbatches, request.micro_batch, request.length)
        ]

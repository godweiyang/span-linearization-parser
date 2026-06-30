"""Packed-batch bookkeeping used to share tokens across variable-length sentences."""

from __future__ import annotations

import numpy as np
import torch

from .tensor import DEVICE


class BatchIndices:
    """Container describing how a packed tensor maps back to batch elements.

    Given a 1-D array ``batch_idxs_np`` of length ``packed_len`` whose i-th
    entry is the batch id of token i, this precomputes the boundary positions
    of each batch element, the per-element sequence lengths and the max length
    (used to size padded tensors elsewhere).
    """

    def __init__(self, batch_idxs_np: np.ndarray):
        self.batch_idxs_np = batch_idxs_np
        self.batch_idxs_torch = torch.from_numpy(batch_idxs_np).to(DEVICE)

        self.batch_size = int(1 + np.max(batch_idxs_np))

        batch_idxs_np_extra = np.concatenate([[-1], batch_idxs_np, [-1]])
        self.boundaries_np = np.nonzero(
            batch_idxs_np_extra[1:] != batch_idxs_np_extra[:-1]
        )[0]
        self.seq_lens_np = self.boundaries_np[1:] - self.boundaries_np[:-1]
        assert len(self.seq_lens_np) == self.batch_size
        self.max_len = int(np.max(self.seq_lens_np))

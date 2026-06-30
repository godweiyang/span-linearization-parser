"""Feature-level dropout that shares a mask across each batch element's tokens."""

from __future__ import annotations

import torch
import torch.nn as nn

from .batching import BatchIndices


class FeatureDropout(nn.Module):
    """Feature-level dropout.

    Takes an input of size ``len x num_features`` and drops each feature with
    probability ``p``. A dropped feature is dropped across the full portion of
    the input that corresponds to a single batch element (i.e. one row of the
    per-batch mask is broadcast to every token of that batch element).
    """

    def __init__(self, p: float = 0.5):
        super().__init__()
        if not 0.0 <= p <= 1.0:
            raise ValueError(
                f"dropout probability has to be between 0 and 1, but got {p}"
            )
        self.p = p

    def forward(self, x: torch.Tensor, batch_idxs: BatchIndices) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        # One mask per batch element, shared across all of its tokens.
        mask = x.new_empty(batch_idxs.batch_size, x.size(-1))
        if self.p == 1.0:
            mask.zero_()
        else:
            mask.bernoulli_(1 - self.p).div_(1 - self.p)
        mask = mask[batch_idxs.batch_idxs_torch]
        return x * mask

"""Bi-affine attention used to score span endpoints."""

from __future__ import annotations

import torch
import torch.nn as nn

from .tensor import DEVICE


class BiAAttention(nn.Module):
    """Bi-Affine attention layer."""

    def __init__(self, hparams):
        super().__init__()
        self.hparams = hparams

        self.weight = nn.Parameter(
            torch.empty(hparams.d_biaffine + 1, hparams.d_biaffine + 1, device=DEVICE)
        )
        nn.init.xavier_uniform_(self.weight)

    def forward(self, input_d, input_e):
        ones_d = torch.ones(input_d.size(0), 1, device=input_d.device)
        ones_e = torch.ones(input_e.size(0), 1, device=input_e.device)

        score = torch.matmul(
            torch.cat([input_d, ones_d], dim=1),
            self.weight,
        )
        score1 = torch.matmul(
            score,
            torch.cat([input_e, ones_e], dim=1).t(),
        )

        return score1

"""Span representation: head/tail projections of fencepost annotations."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpanRep(nn.Module):
    def __init__(self, hparams):
        super().__init__()

        self.dropout_out = nn.Dropout(p=0.33)
        self.hparams = hparams

        self.f_span_h = nn.Linear(hparams.d_model, hparams.d_model)
        self.f_span_c = nn.Linear(hparams.d_model, hparams.d_model)

    def forward(self, output):
        output = self.dropout_out(output)
        span_h = self.f_span_h(output)
        span_c = self.f_span_c(output)
        span_h = F.relu(span_h)
        span_c = F.relu(span_c)
        span = torch.cat([span_h, span_c], dim=0)
        span = self.dropout_out(span)
        span_h, span_c = span.chunk(2, 0)
        span_h = span_h.contiguous()
        span_c = span_c.contiguous()
        return span_h, span_c, span_h, span_c

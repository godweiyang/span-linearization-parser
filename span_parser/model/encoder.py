"""Transformer encoder with an LSTM fallback for the non-partitioned variant."""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .batching import BatchIndices
from .dropout import FeatureDropout
from .feedforward import (
    PartitionedPositionwiseFeedForward,
    PositionwiseFeedForward,
)


class Encoder(nn.Module):
    def __init__(
        self,
        hparams,
        embedding,
        num_layers: int = 1,
        num_heads: int = 2,
        d_kv: int = 32,
        d_ff: int = 1024,
        d_positional=None,
        relu_dropout: float = 0.1,
        residual_dropout: float = 0.1,
        attention_dropout: float = 0.1,
    ):
        super().__init__()
        # Stored in a plain list so the embedding is not re-registered here; it
        # is owned (and serialized) by the top-level ChartParser.
        self.embedding_container = [embedding]
        d_model = embedding.d_embedding
        self.hparams = hparams

        d_k = d_v = d_kv

        self.stacks = []

        for i in range(hparams.num_layers):
            attn = MultiHeadAttention(
                hparams,
                num_heads,
                d_model,
                d_k,
                d_v,
                residual_dropout=residual_dropout,
                attention_dropout=attention_dropout,
                d_positional=d_positional,
            )
            if d_positional is None:
                ff = PositionwiseFeedForward(
                    d_model,
                    d_ff,
                    relu_dropout=relu_dropout,
                    residual_dropout=residual_dropout,
                )
            else:
                ff = PartitionedPositionwiseFeedForward(
                    d_model,
                    d_ff,
                    d_positional,
                    relu_dropout=relu_dropout,
                    residual_dropout=residual_dropout,
                )

            self.add_module(f"attn_{i}", attn)
            self.add_module(f"ff_{i}", ff)

            self.stacks.append((attn, ff))

        self.lstm = nn.LSTM(
            d_model, d_model // 2, 2, bidirectional=True, batch_first=True, dropout=0.2
        )
        self.out_dropout = FeatureDropout(p=0.2)

    def forward(self, xs, pre_words_idxs, batch_idxs: BatchIndices, extra_content_annotations=None):
        emb = self.embedding_container[0]
        res, res_c, timing_signal, batch_idxs = emb(
            xs,
            pre_words_idxs,
            batch_idxs,
            extra_content_annotations=extra_content_annotations,
        )

        if self.hparams.partitioned:
            for attn, ff in self.stacks:
                res, _ = attn(res, batch_idxs)
                res = ff(res, batch_idxs)
        else:
            fp_startpoints = batch_idxs.boundaries_np[:-1]
            fp_endpoints = batch_idxs.boundaries_np[1:] - 1

            res_list = [res[i : j + 1] for i, j in zip(fp_startpoints, fp_endpoints)]
            res_pack_seq = torch.nn.utils.rnn.pack_sequence(
                res_list, enforce_sorted=False
            )
            lstm_out, _ = self.lstm(res_pack_seq)
            res_pad, seq_len = torch.nn.utils.rnn.pad_packed_sequence(
                lstm_out, batch_first=True
            )

            res = torch.cat(
                [res_pad[i, : seq_len[i], :] for i in range(seq_len.size(0))],
                dim=0,
            )
            res = self.out_dropout(res, batch_idxs)

        return res, batch_idxs

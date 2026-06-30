"""Bidirectional character-LSTM word encoder."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .batching import BatchIndices
from .tensor import DEVICE, from_numpy


class CharacterLSTM(nn.Module):
    def __init__(
        self,
        num_embeddings,
        d_embedding,
        d_out,
        char_dropout: float = 0.0,
        normalize: bool = False,
        **kwargs
    ):
        super().__init__()

        self.d_embedding = d_embedding
        self.d_out = d_out

        self.lstm = nn.LSTM(
            self.d_embedding, self.d_out // 2, num_layers=1, bidirectional=True
        )

        self.emb = nn.Embedding(num_embeddings, self.d_embedding, **kwargs)
        self.char_dropout = nn.Dropout(char_dropout)

        if normalize:
            print("This experiment: layer-normalizing after character LSTM")
            self.layer_norm = nn.LayerNorm(self.d_out, elementwise_affine=False, eps=1e-3)
        else:
            self.layer_norm = nn.Identity()

    def forward(self, chars_padded_np, word_lens_np, batch_idxs: BatchIndices):
        # copy to ensure nonnegative stride for successful transfer to pytorch
        decreasing_idxs_np = np.argsort(word_lens_np)[::-1].copy()
        decreasing_idxs_torch = torch.from_numpy(decreasing_idxs_np).to(DEVICE)

        chars_padded = from_numpy(chars_padded_np[decreasing_idxs_np])
        word_lens = from_numpy(word_lens_np[decreasing_idxs_np])

        inp_sorted = nn.utils.rnn.pack_padded_sequence(
            chars_padded, word_lens_np[decreasing_idxs_np], batch_first=True
        )
        inp_sorted_emb = nn.utils.rnn.PackedSequence(
            self.char_dropout(self.emb(inp_sorted.data)), inp_sorted.batch_sizes
        )
        _, (lstm_out, _) = self.lstm(inp_sorted_emb)

        lstm_out = torch.cat([lstm_out[0], lstm_out[1]], -1)

        # Undo sorting by decreasing word length.
        res = torch.zeros_like(lstm_out)
        res.index_copy_(0, decreasing_idxs_torch, lstm_out)

        res = self.layer_norm(res)
        return res

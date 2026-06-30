"""Scaled dot-product and multi-head attention modules.

Supports the *partitioned* variant used by the original paper, where the
content and positional halves of the embedding are projected by separate
parameter sets before being concatenated back together.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .batching import BatchIndices
from .dropout import FeatureDropout
from .tensor import DEVICE


class ScaledAttention(nn.Module):
    def __init__(self, hparams, attention_dropout: float = 0.1):
        super().__init__()
        self.hparams = hparams
        self.temper = hparams.d_model ** 0.5
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, q, k, v, attn_mask=None):
        # q: [batch, slot, feat], k: [batch, slot, feat], v: [batch, slot, feat]
        attn = torch.bmm(q, k.transpose(1, 2)) / self.temper

        if attn_mask is not None:
            assert attn_mask.shape == attn.shape, (
                f"Attention mask shape {attn_mask.shape} mismatch "
                f"with attention logit tensor shape {attn.shape}."
            )
            attn = attn.masked_fill(attn_mask, float("-inf"))

        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        output = torch.bmm(attn, v)

        return output, attn


class MultiHeadAttention(nn.Module):
    """Multi-head attention module (supports partitioned content/positional)."""

    def __init__(
        self,
        hparams,
        n_head,
        d_model,
        d_k,
        d_v,
        residual_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        d_positional=None,
    ):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        self.hparams = hparams

        if d_positional is None:
            self.partitioned = False
        else:
            self.partitioned = True

        if self.partitioned:
            self.d_content = d_model - d_positional
            self.d_positional = d_positional

            self.w_qs1 = nn.Parameter(
                torch.empty(n_head, self.d_content, d_k // 2, device=DEVICE)
            )
            self.w_ks1 = nn.Parameter(
                torch.empty(n_head, self.d_content, d_k // 2, device=DEVICE)
            )
            self.w_vs1 = nn.Parameter(
                torch.empty(n_head, self.d_content, d_v // 2, device=DEVICE)
            )

            self.w_qs2 = nn.Parameter(
                torch.empty(n_head, self.d_positional, d_k // 2, device=DEVICE)
            )
            self.w_ks2 = nn.Parameter(
                torch.empty(n_head, self.d_positional, d_k // 2, device=DEVICE)
            )
            self.w_vs2 = nn.Parameter(
                torch.empty(n_head, self.d_positional, d_v // 2, device=DEVICE)
            )

            nn.init.xavier_normal_(self.w_qs1)
            nn.init.xavier_normal_(self.w_ks1)
            nn.init.xavier_normal_(self.w_vs1)

            nn.init.xavier_normal_(self.w_qs2)
            nn.init.xavier_normal_(self.w_ks2)
            nn.init.xavier_normal_(self.w_vs2)
        else:
            self.w_qs = nn.Parameter(torch.empty(n_head, d_model, d_k, device=DEVICE))
            self.w_ks = nn.Parameter(torch.empty(n_head, d_model, d_k, device=DEVICE))
            self.w_vs = nn.Parameter(torch.empty(n_head, d_model, d_v, device=DEVICE))

            nn.init.xavier_normal_(self.w_qs)
            nn.init.xavier_normal_(self.w_ks)
            nn.init.xavier_normal_(self.w_vs)

        self.attention = ScaledAttention(hparams, attention_dropout=attention_dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-3)

        if not self.partitioned:
            self.proj = nn.Linear(n_head * d_v, d_model, bias=False)
        else:
            self.proj1 = nn.Linear(n_head * (d_v // 2), self.d_content, bias=False)
            self.proj2 = nn.Linear(n_head * (d_v // 2), self.d_positional, bias=False)

        self.residual_dropout = FeatureDropout(residual_dropout)

    def split_qkv_packed(self, inp, qk_inp=None):
        v_inp_repeated = inp.repeat(self.n_head, 1).view(
            self.n_head, -1, inp.size(-1)
        )  # n_head x len_inp x d_model
        if qk_inp is None:
            qk_inp_repeated = v_inp_repeated
        else:
            qk_inp_repeated = qk_inp.repeat(self.n_head, 1).view(
                self.n_head, -1, qk_inp.size(-1)
            )

        if not self.partitioned:
            q_s = torch.bmm(qk_inp_repeated, self.w_qs)  # n_head x len_inp x d_k
            k_s = torch.bmm(qk_inp_repeated, self.w_ks)  # n_head x len_inp x d_k
            v_s = torch.bmm(v_inp_repeated, self.w_vs)  # n_head x len_inp x d_v
        else:
            q_s = torch.cat(
                [
                    torch.bmm(qk_inp_repeated[:, :, : self.d_content], self.w_qs1),
                    torch.bmm(qk_inp_repeated[:, :, self.d_content :], self.w_qs2),
                ],
                -1,
            )
            k_s = torch.cat(
                [
                    torch.bmm(qk_inp_repeated[:, :, : self.d_content], self.w_ks1),
                    torch.bmm(qk_inp_repeated[:, :, self.d_content :], self.w_ks2),
                ],
                -1,
            )
            v_s = torch.cat(
                [
                    torch.bmm(v_inp_repeated[:, :, : self.d_content], self.w_vs1),
                    torch.bmm(v_inp_repeated[:, :, self.d_content :], self.w_vs2),
                ],
                -1,
            )
        return q_s, k_s, v_s

    def pad_and_rearrange(self, q_s, k_s, v_s, batch_idxs: BatchIndices):
        n_head = self.n_head
        d_k, d_v = self.d_k, self.d_v

        len_padded = batch_idxs.max_len
        mb_size = batch_idxs.batch_size
        q_padded = q_s.new_zeros(n_head, mb_size, len_padded, d_k)
        k_padded = k_s.new_zeros(n_head, mb_size, len_padded, d_k)
        v_padded = v_s.new_zeros(n_head, mb_size, len_padded, d_v)
        invalid_mask = torch.ones(
            mb_size, len_padded, dtype=torch.bool, device=q_s.device
        )

        for i, (start, end) in enumerate(
            zip(batch_idxs.boundaries_np[:-1], batch_idxs.boundaries_np[1:])
        ):
            q_padded[:, i, : end - start, :] = q_s[:, start:end, :]
            k_padded[:, i, : end - start, :] = k_s[:, start:end, :]
            v_padded[:, i, : end - start, :] = v_s[:, start:end, :]
            invalid_mask[i, : end - start] = False

        return (
            q_padded.view(-1, len_padded, d_k),
            k_padded.view(-1, len_padded, d_k),
            v_padded.view(-1, len_padded, d_v),
            invalid_mask.unsqueeze(1)
            .expand(mb_size, len_padded, len_padded)
            .repeat(n_head, 1, 1),
            (~invalid_mask).repeat(n_head, 1),
        )

    def combine_v(self, outputs):
        n_head = self.n_head
        outputs = outputs.view(n_head, -1, self.d_v)

        if not self.partitioned:
            outputs = outputs.transpose(0, 1).contiguous().view(-1, n_head * self.d_v)
            outputs = self.proj(outputs)
        else:
            d_v1 = self.d_v // 2
            outputs1 = outputs[:, :, :d_v1]
            outputs2 = outputs[:, :, d_v1:]
            outputs1 = outputs1.transpose(0, 1).contiguous().view(-1, n_head * d_v1)
            outputs2 = outputs2.transpose(0, 1).contiguous().view(-1, n_head * d_v1)
            outputs = torch.cat(
                [
                    self.proj1(outputs1),
                    self.proj2(outputs2),
                ],
                -1,
            )

        return outputs

    def forward(self, inp, batch_idxs: BatchIndices, qk_inp=None):
        residual = inp

        q_s, k_s, v_s = self.split_qkv_packed(inp, qk_inp=qk_inp)

        q_padded, k_padded, v_padded, attn_mask, output_mask = self.pad_and_rearrange(
            q_s, k_s, v_s, batch_idxs
        )

        outputs_padded, attns_padded = self.attention(
            q_padded, k_padded, v_padded, attn_mask=attn_mask
        )
        outputs = outputs_padded[output_mask]
        outputs = self.combine_v(outputs)

        outputs = self.residual_dropout(outputs, batch_idxs)

        return self.layer_norm(outputs + residual), attns_padded

"""Date-query residual adapter for an existing diffusion backbone.

Inspired by AnytimeFormer's time-aware decoder, adapted to patch tokens and
diffusion-step conditioning. No TV, curve filtering, or reflectance labels.
"""
import math

import torch
from torch import nn


class TimeQueryResidual(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        if hidden_size % 2 or hidden_size % num_heads:
            raise ValueError('Even hidden size divisible by number of heads required')
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.norm_memory = nn.LayerNorm(hidden_size)
        self.q = nn.Linear(hidden_size, hidden_size)
        self.k = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        denom = 10000 ** (2 * torch.div(torch.arange(hidden_size), 2, rounding_mode='floor') / hidden_size)
        self.register_buffer('date_denom', denom, persistent=False)
        self.reset_gate()

    def reset_gate(self):
        # Only the gate is zero; attention projections remain trainable after
        # the gate's first update. Zeroing both would make the branch dead.
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, features, diffusion_embedding, query_dates, sequence_valid=None):
        b, t = query_dates.shape
        bt, n, d = features.shape
        if bt != b * t or d != self.hidden_size:
            raise ValueError('Expected features (B*T,N,D) and raw dates (B,T)')
        if sequence_valid is None:
            sequence_valid = torch.ones_like(query_dates, dtype=torch.bool)
        if sequence_valid.shape != query_dates.shape or not sequence_valid.any(dim=1).all():
            raise ValueError('Each sequence needs at least one valid date')
        sequence_valid = sequence_valid.bool()
        if not torch.isfinite(query_dates[sequence_valid]).all():
            raise ValueError('Raw dates must be finite at valid frames')
        dates = torch.where(sequence_valid, query_dates, torch.zeros_like(query_dates))
        phase = dates.to(features.dtype)[..., None] / self.date_denom.to(features)
        embedding = torch.empty_like(phase)
        embedding[..., 0::2] = phase[..., 0::2].sin()
        embedding[..., 1::2] = phase[..., 1::2].cos()
        # Same spatial patch across dates. Padded frames cannot be keys/values.
        memory = features.reshape(b, t, n, d).permute(0, 2, 1, 3)
        memory = self.norm_memory(memory)
        h, dh = self.num_heads, d // self.num_heads
        q = self.q(embedding).reshape(b, t, h, dh).permute(0, 2, 1, 3)[:, None]
        k = self.k(memory).reshape(b, n, t, h, dh).permute(0, 1, 3, 2, 4)
        v = self.v(memory).reshape(b, n, t, h, dh).permute(0, 1, 3, 2, 4)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
        logits = logits.masked_fill(~sequence_valid[:, None, None, None, :], float('-inf'))
        z = (logits.softmax(dim=-1) @ v).permute(0, 1, 3, 2, 4).reshape(b, n, t, d)
        residual = self.proj(z).permute(0, 2, 1, 3)
        gate = self.gate(diffusion_embedding).tanh()[:, None, None, :]
        residual = residual * gate * sequence_valid[:, :, None, None]
        return features + residual.reshape(bt, n, d)

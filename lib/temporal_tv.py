"""Opt-in reflectance TV on the imputed trajectory, using actual calendar days.

This is an irregular-date adaptation of daily TV, not an NDVI or derivative-
matching loss. Clear input observations remain fixed anchors. Hidden reference
values never enter the TV term. Reconstruction retains its original definition.
"""
from __future__ import annotations

import math
import torch


class ReflectanceTVLoss:
    def __init__(self, config):
        self.weight = float(config.get('weight', 0.01))
        self.max_gap_days = float(config.get('max_gap_days', 30.0))
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError('TV weight must be finite and nonnegative')
        if not math.isfinite(self.max_gap_days) or self.max_gap_days <= 0:
            raise ValueError('TV max_gap_days must be finite and positive')

    def __call__(self, predicted, observed, mask, dates, cloud_mask,
                 frame_valid=None, rescaled=True):
        if predicted.ndim != 5 or observed.shape != predicted.shape:
            raise ValueError('TV expects matching B,T,C,H,W tensors')
        b, t, _, h, w = predicted.shape
        if mask.shape != (b, t, 1, h, w) or dates.shape != (b, t):
            raise ValueError('TV date/mask dimensions do not match predictions')
        if cloud_mask is None or cloud_mask.shape != mask.shape:
            raise ValueError('TV requires real cloud masks for observed anchors')
        if frame_valid is None:
            frame_valid = torch.ones((b, t), dtype=torch.bool, device=predicted.device)
        if frame_valid.shape != (b, t):
            raise ValueError('TV frame validity must have shape B,T')
        frame_valid = frame_valid.bool()
        if not torch.isfinite(predicted).all() or not torch.isfinite(dates[frame_valid]).all():
            raise FloatingPointError('Nonfinite TV predictions or valid dates')
        pred = (predicted + 1) / 2 if rescaled else predicted
        obs = (observed + 1) / 2 if rescaled else observed
        missing = mask > 0
        known = (cloud_mask == 0) & torch.isfinite(obs)
        available = (missing | known) & frame_valid[:, :, None, None, None]
        # Only genuinely observed inputs are anchors; hidden labels cannot leak.
        trajectory = torch.where(missing, pred, torch.nan_to_num(obs).detach())
        gap = dates[:, 1:].float() - dates[:, :-1].float()
        pair_frames = frame_valid[:, 1:] & frame_valid[:, :-1]
        if ((gap < 0) & pair_frames).any():
            raise ValueError('TV dates must be sorted elapsed days, including across years')
        valid_time = pair_frames & (gap > 0) & (gap <= self.max_gap_days)
        eligible = (available[:, 1:] & available[:, :-1]
                    & (missing[:, 1:] | missing[:, :-1])
                    & valid_time[:, :, None, None, None])
        safe_gap = torch.where(valid_time, gap, torch.ones_like(gap))
        rates = (trajectory[:, 1:] - trajectory[:, :-1]).abs() / safe_gap[:, :, None, None, None]
        count = eligible.sum()
        tv = torch.where(eligible, rates, torch.zeros_like(rates)).sum() / count.clamp_min(1)
        weighted = self.weight * tv
        return weighted, {'tv_loss_per_day': tv, 'tv_weighted': weighted,
                          'valid_tv_values': count.detach()}

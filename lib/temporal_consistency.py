"""Opt-in clean-sample objectives for irregularly dated image sequences.

Dates are elapsed calendar days, never rounded model embeddings or diffusion steps.
Reflectance losses use the repository's [0, 1] DN/8000 scale. Derivatives are per
``time_unit_days``; the weights therefore must be tuned for that declared unit.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def masked_mean(values, valid):
    valid = valid.expand_as(values)
    return torch.where(valid, values, torch.zeros_like(values)).sum() / valid.sum().clamp_min(1)


class TemporalConsistencyLoss:
    def __init__(self, config):
        self.observed_weight = float(config.get('observed_weight', 0.1))
        self.slope_weight = float(config.get('slope_weight', 0.1))
        self.curvature_weight = float(config.get('curvature_weight', 0.01))
        self.time_unit_days = float(config.get('time_unit_days', 10.0))
        self.max_gap_days = float(config.get('max_gap_days', 30.0))
        self.huber_beta = float(config.get('huber_beta', 0.02))
        self.event_scale = float(config.get('event_scale', 0.05))
        for name in ('observed_weight', 'slope_weight', 'curvature_weight'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        for name in ('time_unit_days', 'max_gap_days', 'huber_beta', 'event_scale'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')

    def __call__(self, predicted, target, mask, dates, cloud_mask, frame_valid=None, rescaled=True):
        if predicted.ndim != 5 or target.shape != predicted.shape:
            raise ValueError('Expected matching B,T,C,H,W predictions and targets')
        b, t, _, h, w = predicted.shape
        if dates.shape != (b, t) or mask.shape != (b, t, 1, h, w):
            raise ValueError('Date/mask dimensions do not match the sequence')
        if cloud_mask is None or cloud_mask.shape != mask.shape:
            raise ValueError('Real cloud_mask is required to exclude invalid supervision')
        if frame_valid is None:
            frame_valid = torch.ones((b, t), device=target.device, dtype=torch.bool)
        frame_valid = frame_valid.bool()
        if frame_valid.shape != (b, t):
            raise ValueError('frame_valid must have shape B,T')
        if not torch.isfinite(dates[frame_valid]).all():
            raise ValueError('Valid frames must have finite raw calendar dates')
        if not torch.isfinite(predicted).all():
            raise FloatingPointError('Nonfinite model predictions')

        pred = (predicted + 1) / 2 if rescaled else predicted
        ref = (target + 1) / 2 if rescaled else target
        finite = torch.isfinite(ref)
        ref = torch.nan_to_num(ref)
        frames = frame_valid[:, :, None, None, None]
        clear = frames & finite & (cloud_mask == 0)
        missing = mask > 0
        imputation = masked_mean((pred - ref).square(), clear & missing)
        observed = masked_mean((pred - ref).square(), clear & ~missing)
        zero = pred.sum() * 0
        slope, curvature = zero, zero
        pair_count, triple_count = zero.detach(), zero.detach()

        # Unmasked observations are anchors. Their raw model predictions still
        # receive the separate observed loss above, before inference passthrough.
        trajectory = torch.where(missing, pred, ref.detach())
        dt_days = dates[:, 1:].float() - dates[:, :-1].float()
        valid_pair_frames = frame_valid[:, 1:] & frame_valid[:, :-1]
        if ((dt_days < 0) & valid_pair_frames).any():
            raise ValueError('Raw dates must be chronologically ordered across year boundaries')
        pair_time = valid_pair_frames & (dt_days > 0) & (dt_days <= self.max_gap_days)
        dt = (dt_days / self.time_unit_days).clamp_min(1e-6)[:, :, None, None, None]
        if t > 1:
            velocity = (trajectory[:, 1:] - trajectory[:, :-1]) / dt
            ref_velocity = (ref[:, 1:] - ref[:, :-1]) / dt
            pair_valid = (clear[:, 1:] & clear[:, :-1]
                          & (missing[:, 1:] | missing[:, :-1])
                          & pair_time[:, :, None, None, None])
            slope = masked_mean(F.smooth_l1_loss(velocity, ref_velocity, reduction='none', beta=self.huber_beta), pair_valid)
            pair_count = pair_valid.sum().detach()
        if t > 2:
            center_dt = (dt[:, 1:] + dt[:, :-1]) / 2
            acceleration = (velocity[:, 1:] - velocity[:, :-1]) / center_dt
            ref_acceleration = (ref_velocity[:, 1:] - ref_velocity[:, :-1]) / center_dt
            # Only reliable training triples are regularized in this first-stage
            # experiment. No synthetic reference is assigned to real cloudy dates.
            triple_valid = (clear[:, 2:] & clear[:, 1:-1] & clear[:, :-2]
                            & (missing[:, 2:] | missing[:, 1:-1] | missing[:, :-2])
                            & (pair_time[:, 1:] & pair_time[:, :-1])[:, :, None, None, None])
            # Fixed, bounded event gate: real training-reference curvature reduces
            # smoothing pressure. It cannot learn to switch off the entire loss.
            event_weight = (1 / (1 + (ref_acceleration.detach() / self.event_scale).square())).clamp_min(0.1)
            penalty = F.smooth_l1_loss(acceleration, torch.zeros_like(acceleration), reduction='none', beta=self.huber_beta)
            curvature = masked_mean(event_weight * penalty, triple_valid)
            triple_count = triple_valid.sum().detach()

        total = imputation + self.observed_weight * observed + self.slope_weight * slope + self.curvature_weight * curvature
        terms = {'imputation_mse': imputation, 'observed_mse': observed,
                 'slope_loss': slope, 'curvature_loss': curvature, 'total_loss': total,
                 'valid_slope_values': pair_count, 'valid_curvature_values': triple_count}
        return total, terms

"""Explicit sliding-window policies with reproducible noise and seam diagnostics."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def impute_with_policy(x, mask, date, cond, temporal_window, pipeline, steps,
                       generator, next_window, stitch_mode='weighted', shared_noise=True,
                       diagnostics=None, query_dates=None, sequence_valid=None):
    if stitch_mode not in {'weighted', 'legacy_switch'}:
        raise ValueError(f'Unknown stitch_mode: {stitch_mode}')
    if x.shape[0] != 1 or temporal_window < 2 or x.shape[1] < 1:
        raise ValueError('Sliding-window inference requires B=1, T>=1 and window>=2')
    length = x.shape[1]
    if query_dates is not None:
        if query_dates.shape != x.shape[:2]:
            raise ValueError('Raw query dates must match the unpadded sequence')
        if sequence_valid is None:
            sequence_valid = torch.ones_like(query_dates, dtype=torch.bool)
    if length < temporal_window:
        pad = temporal_window - length
        x = F.pad(x, (0, 0, 0, 0, 0, 0, 0, pad))
        mask = F.pad(mask, (0, 0, 0, 0, 0, 0, 0, pad))
        date = F.pad(date, (0, pad)) if date is not None else None
        cond = F.pad(cond, (0, 0, 0, 0, 0, 0, 0, pad)) if cond is not None else None
        if query_dates is not None:
            query_dates = F.pad(query_dates, (0, pad))
            sequence_valid = F.pad(sequence_valid, (0, pad), value=False)
    full_length = x.shape[1]
    # One independent noise field per absolute sequence position. Overlapping
    # windows reuse it; different dates do NOT receive identical noise fields.
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype) if shared_noise else None
    output = torch.zeros_like(x)
    denominator = torch.zeros((1, full_length, 1, 1, 1), device=x.device, dtype=x.dtype)
    counts = torch.zeros(full_length, dtype=torch.int64)
    coverage = mask.mean(dim=(0, 2, 3, 4))
    windows, switches = [], []
    start, end, previous_end = 0, temporal_window, 0
    while True:
        kwargs = {'generator': generator, 'num_inference_steps': steps}
        if query_dates is not None:
            kwargs.update(query_dates=query_dates[:, start:end], sequence_valid=sequence_valid[:, start:end])
        if noise is not None:
            kwargs['initial_noise'] = noise[:, start:end]
        chunk = pipeline(x[:, start:end], mask[:, start:end],
                         date[:, start:end] if date is not None else None,
                         cond[:, start:end] if cond is not None else None, **kwargs)
        row = {'start': start, 'end_exclusive': min(end, length)}
        if start > 0:
            overlap_end = min(previous_end, end)
            previous = output[:, start:overlap_end]
            if stitch_mode == 'weighted':
                previous = previous / denominator[:, start:overlap_end].clamp_min(1e-12)
            difference = (previous - chunk[:, :overlap_end-start]).abs()
            missing = (mask[:, start:overlap_end] > 0).expand_as(difference)
            row['overlap_mae_masked'] = float(difference[missing].mean()) if missing.any() else None
            if stitch_mode == 'legacy_switch':
                switch = start + int(difference.mean(dim=(0, 2, 3, 4)).argmin())
                switches.append(switch)
                row['switch_index'] = switch
                output[:, switch:end] = chunk[:, switch-start:]
        elif stitch_mode == 'legacy_switch':
            output[:, start:end] = chunk
        if stitch_mode == 'weighted':
            positions = torch.arange(end-start, device=x.device, dtype=x.dtype)
            weights = (1 + torch.minimum(positions, (end-start-1)-positions))[None, :, None, None, None]
            output[:, start:end] += weights * chunk
            denominator[:, start:end] += weights
        counts[start:end] += 1
        windows.append(row)
        if end >= full_length:
            break
        previous_end = end
        new_start, end = next_window(start, full_length, temporal_window, coverage)
        if new_start <= start or new_start >= previous_end:
            raise RuntimeError('Temporal windows must advance and overlap')
        start = new_start
    if stitch_mode == 'weighted':
        output = output / denominator.clamp_min(1e-12)
        # Preserve the pipeline's exact observed values after floating-point blending.
        output = torch.where(mask > 0, output, ((x + 1) / 2).clamp(0, 1))
    if diagnostics is not None:
        diagnostics.update({'stitch_mode': stitch_mode, 'shared_noise': shared_noise,
                            'windows': windows, 'switch_indices': switches,
                            'coverage_count': counts[:length].tolist()})
    return output[:, :length]

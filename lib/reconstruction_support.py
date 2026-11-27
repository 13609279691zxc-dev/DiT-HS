"""One pixel population for reconstruction supervision, selection and reporting."""
import math
import os
from contextlib import contextmanager

import torch

SUPPORT_VERSION = 'clear_observed_occluded_v1'
SELECTION_VERSION = 'full_sequence_fp32_ema_pooled_rmse_v1'


def target_and_support(batch, *, rescaled=True, occluded=True):
    """Return DN/8000 target and B,T,H,W support; tensors use B,T,C,H,W."""
    y = batch['y'].float()
    if y.ndim != 5:
        raise ValueError('Expected target B,T,C,H,W')
    target = (y + 1) / 2 if rescaled else y
    valid = torch.isfinite(target).all(2) & (target.amax(2) > 0)
    cloud = batch['cloud_mask']
    if cloud.shape != y.shape[:2] + (1,) + y.shape[-2:]:
        raise ValueError('cloud_mask must be B,T,1,H,W')
    valid &= torch.isfinite(cloud[:, :, 0]) & (cloud[:, :, 0] <= .5)
    seq = batch['sequence_valid']
    if seq.shape != y.shape[:2]:
        raise ValueError('sequence_valid must be B,T')
    valid &= (seq > 0)[:, :, None, None]
    if 'masks_valid_obs' in batch:
        obs = batch['masks_valid_obs']
        if obs.shape != y.shape[:2]:
            raise ValueError('masks_valid_obs must be B,T')
        valid &= (obs > 0)[:, :, None, None]
    if occluded:
        masks = batch['masks']
        if masks.shape != cloud.shape:
            raise ValueError('masks must be B,T,1,H,W')
        valid &= torch.isfinite(masks[:, :, 0]) & (masks[:, :, 0] > .5)
    return target, valid


def selected_values(prediction, target, support):
    mask = support.unsqueeze(2).expand_as(target)
    return prediction[mask], target[mask]


def supported_mse(prediction, target, support):
    """No clipping in training: out-of-range predictions retain a gradient."""
    p, y = selected_values(prediction, target, support)
    if not torch.isfinite(p).all():
        raise FloatingPointError('Non-finite prediction on supervised pixels')
    if not p.numel():
        return p.sum(), 0
    return (p - y).square().mean(), p.numel()


class PooledReconstruction:
    def __init__(self):
        self.sse = 0.
        self.count = 0

    def add(self, prediction, target, support):
        p, y = selected_values(prediction, target, support)
        if not torch.isfinite(p).all():
            raise FloatingPointError('Non-finite evaluation prediction')
        self.sse += float((p.double() - y.double()).square().sum())
        self.count += p.numel()

    def report(self):
        if not self.count:
            raise ValueError('No eligible reconstruction pixels')
        return {'sse': self.sse, 'count': self.count,
                'mse': self.sse / self.count, 'rmse': math.sqrt(self.sse / self.count)}


@contextmanager
def inference_seed(seed):
    previous = os.environ.get('DIFFUSION_SEED')
    os.environ['DIFFUSION_SEED'] = str(seed)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('DIFFUSION_SEED', None)
        else:
            os.environ['DIFFUSION_SEED'] = previous


@torch.no_grad()
def reconstruction_validation(model, loader, *, device, temporal_window=15,
                              prediction_type='sample', rescaled=True, seed=19, limit=None):
    """Same one-step, clipped FP32 sliding-sequence inference used in final eval."""
    from diffusers.schedulers import DPMSolverMultistepScheduler
    from lib.data_utils import to_device
    from lib.trainerDiff_SARv4 import validation_random_state
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Selection requires FP32 model/EMA parameters')
    model.eval()
    pooled = PooledReconstruction()
    patches = 0
    with validation_random_state(seed), inference_seed(seed), torch.autocast(device_type=torch.device(device).type, enabled=False):
        # Importing legacy inference code initializes default generators: contain it too.
        from lib.eval_tools_diffusion import Predict_pipeline, impute_sequence_SDT
        pipeline = Predict_pipeline(model, DPMSolverMultistepScheduler(
            num_train_timesteps=1000, prediction_type=prediction_type), device)
        for batch in loader:
            if batch['y'].shape[0] != 1:
                raise ValueError('Full-sequence selection requires batch_size=1')
            batch = to_device(batch, device)
            pred = impute_sequence_SDT(model, batch, temporal_window, pipeline, 1, ifDate=True, ifCond=True)
            target, valid = target_and_support(batch, rescaled=rescaled)
            pooled.add(pred.float().clamp(0, 1), target.clamp(0, 1), valid)
            patches += 1
            if limit is not None and patches >= limit:
                break
    return dict(pooled.report(), patches=patches, seed=seed, precision='fp32',
                support_version=SUPPORT_VERSION, selection_version=SELECTION_VERSION)

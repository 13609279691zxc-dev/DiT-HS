import logging
import os
import time
import random
import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from omegaconf import DictConfig, OmegaConf
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from lib import logger
from lib.data_utils import to_device
from lib.logger import AverageMeter
from lib.loss import TrainLoss
from lib.temporal_consistency import TemporalConsistencyLoss
from lib.temporal_tv import ReflectanceTVLoss
from lib.prodict_fallback import Prodict
from lib.topo_utils import parse_hillshade_config, hillshade_geometry_signature, assert_checkpoint_hillshade_geometry
from lib.run_protocol import assert_run_protocol, capture_rng, restore_rng
from lib.reconstruction_support import target_and_support, supported_mse, reconstruction_validation


@contextmanager
def validation_random_state(seed):
    """Repeat validation masks/noise/crops without changing training RNG streams."""
    if seed is None:
        yield
        return
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            np.random.seed(int(seed))
            random.seed(int(seed))
            torch.manual_seed(int(seed))
            yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def seconds_to_dd_hh_mm_ss(seconds_elapsed: int) -> Tuple[int, int, int, int]:
    days = seconds_elapsed // (24 * 3600)
    seconds_remainder = seconds_elapsed % (24 * 3600)
    hours = seconds_remainder // 3600
    seconds_remainder %= 3600
    minutes = seconds_remainder // 60
    seconds_remainder %= 60
    seconds = seconds_remainder
    return days, hours, minutes, seconds


def format_duration(seconds_elapsed: float) -> str:
    days, hours, minutes, seconds = seconds_to_dd_hh_mm_ss(max(0, int(seconds_elapsed)))
    return f'{days}d {hours}h {minutes}m {seconds}s'


class ModelEma:
    def __init__(self, model, decay: float = 0.999):
        self.module = deepcopy(model).eval()
        self.decay = float(decay)
        for param in self.module.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def copy_from(self, model) -> None:
        self.module.load_state_dict(model.state_dict(), strict=True)

    @torch.no_grad()
    def update(self, model) -> None:
        ema_state = self.module.state_dict()
        model_state = model.state_dict()
        for key, ema_val in ema_state.items():
            model_val = model_state[key].detach().to(device=ema_val.device)
            if torch.is_floating_point(ema_val):
                ema_val.mul_(self.decay).add_(model_val.to(dtype=ema_val.dtype), alpha=1.0 - self.decay)
            else:
                ema_val.copy_(model_val)

    def state_dict(self):
        return self.module.state_dict()

    def load_state_dict(self, state_dict) -> None:
        self.module.load_state_dict(state_dict, strict=True)


class Trainer:
    def __init__(
            self,
            args: DictConfig,
            train_loader: torch.utils.data.dataloader.DataLoader,
            val_loader: torch.utils.data.dataloader.DataLoader,
            model,
            noise_scheduler,
            optimizer,
            scheduler
    ):
        self.args = args
        hs_config = parse_hillshade_config(args.get('data', {}).get('hillshade'))
        self.hillshade_geometry = hillshade_geometry_signature(hs_config) if hs_config.enabled else None
        self.use_wandb = bool('wandb' in args)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.precision = str(args.get('precision', 'fp32')).lower()
        if self.precision not in {'fp32', 'bf16'}:
            raise ValueError('precision must be fp32 or bf16')
        if self.precision == 'bf16' and (self.device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
            raise ValueError('BF16 training requires a supported CUDA GPU')
        protocol = args.get('run_protocol')
        self.run_protocol = OmegaConf.to_container(protocol, resolve=True) if OmegaConf.is_config(protocol) else protocol

        self.CTHW = self.args.data.ifCTHW

        self.dataloader = {'train': train_loader, 'val': val_loader}
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.model.to(self.device)
        self.args.accum_iter = self.args.get('accum_iter', 1)
        self.max_train_iters = int(self.args.get('max_train_iters', 0) or 0)
        self.stop_training = False
        self.optimizer_step = 0

        self.compute_losses = TrainLoss(self.args.loss)
        self.loss_fn = F.mse_loss
        temporal_cfg = self.args.get('temporal_loss', {})
        self.temporal_objective = TemporalConsistencyLoss(temporal_cfg) if temporal_cfg.get('enabled', False) else None
        tv_cfg = self.args.get('temporal_tv', {})
        self.tv_objective = ReflectanceTVLoss(tv_cfg) if tv_cfg.get('enabled', False) else None
        self.last_loss_terms = {}
        self.valid_pixel_supervision = bool(args.get('valid_pixel_supervision', {}).get('enabled', False))
        self.reconstruction_selection = bool(args.get('validation_reconstruction', {}).get('enabled', False))
        if self.valid_pixel_supervision and (self.CTHW or self.temporal_objective is not None or self.tv_objective is not None):
            raise ValueError('Unified reconstruction currently requires BTCHW and plain reconstruction MSE')
        if self.reconstruction_selection and not self.valid_pixel_supervision:
            raise ValueError('Reconstruction selection requires the shared valid-pixel supervision')

        self.train_stats = self._stats_meter(stats_type='loss')
        self.val_stats = self._stats_meter(stats_type='loss')
        self.train_metrics = self._stats_meter(stats_type='metrics')
        self.val_metrics = self._stats_meter(stats_type='metrics')

        self.best_loss = np.inf
        self.best_monitor_name = 'train_loss'
        self.epoch_best_loss = np.nan

        self.early_stopping = getattr(self.args, 'early_stopping', None)
        self.early_stopping_enabled = bool(
            self.early_stopping is not None and getattr(self.early_stopping, 'enabled', False)
        )
        self.early_stopping_patience = int(
            getattr(self.early_stopping, 'patience', 0) if self.early_stopping is not None else 0
        )
        self.early_stopping_min_delta = float(
            getattr(self.early_stopping, 'min_delta', 0.0) if self.early_stopping is not None else 0.0
        )
        self.early_stopping_monitor = str(
            getattr(self.early_stopping, 'monitor', 'auto') if self.early_stopping is not None else 'auto'
        ).strip().lower()
        if self.early_stopping_monitor not in {'auto', 'train_loss', 'val_loss', 'val_masked_rmse'}:
            self.early_stopping_monitor = 'auto'
        if self.early_stopping_patience <= 0:
            self.early_stopping_enabled = False
        self.no_improve_epochs = 0
        self.early_stop_reason = None

        self.ema_cfg = getattr(self.args, 'ema', None)
        self.ema_enabled = bool(self.ema_cfg is not None and getattr(self.ema_cfg, 'enabled', False))
        self.ema_decay = float(getattr(self.ema_cfg, 'decay', 0.999)) if self.ema_enabled else 0.0
        self.ema_update_after_step = int(getattr(self.ema_cfg, 'update_after_step', 0)) if self.ema_enabled else 0
        self.ema_update_every = max(1, int(getattr(self.ema_cfg, 'update_every', 1))) if self.ema_enabled else 1
        self.ema_use_for_eval = bool(getattr(self.ema_cfg, 'use_for_eval', True)) if self.ema_enabled else False
        self.ema = ModelEma(self.model, decay=self.ema_decay) if self.ema_enabled else None
        if self.ema is not None:
            self.ema.copy_from(self.model)

        os.makedirs(self.args.save_dir, exist_ok=True)
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        self.args.path_model_best = os.path.join(self.args.checkpoint_dir, 'Model_best.pth')
        self.args.path_model_last = os.path.join(self.args.checkpoint_dir, 'Model_last.pth')
        self.logger = logger.prepare_logger(
            'train_logger',
            level=logging.INFO,
            log_to_console=True,
            log_file=os.path.join(args.save_dir, 'training.log'),
        )
        if self.early_stopping_enabled:
            self.logger.info(
                'Early stopping enabled: patience=%d, min_delta=%.8f, monitor=%s',
                self.early_stopping_patience,
                self.early_stopping_min_delta,
                self.early_stopping_monitor,
            )
        else:
            self.logger.info('Early stopping disabled.')
        if self.ema_enabled:
            self.logger.info(
                'EMA enabled: decay=%.6f, update_after_step=%d, update_every=%d, use_for_eval=%s',
                self.ema_decay,
                self.ema_update_after_step,
                self.ema_update_every,
                self.ema_use_for_eval,
            )
        else:
            self.logger.info('EMA disabled.')

        self.noise_scheduler = noise_scheduler

        if self.use_wandb:
            os.makedirs(self.args.wandb.dir, exist_ok=True)
            wandb.init(**self.args.wandb, settings=wandb.Settings(start_method="fork"))
            wandb.config.update(OmegaConf.to_container(self.args))
            self.writer = None
        else:
            os.makedirs(os.path.join(self.args.save_dir, 'tb'), exist_ok=True)
            self.writer = SummaryWriter(log_dir=os.path.join(self.args.save_dir, 'tb'))

        if self.args.resume and self.args.pretrained_path:
            self._resume(path=self.args.pretrained_path)
        else:
            self.logger.info('\nTraining from scratch.\n')
            self.epoch = 0
            self.iter = 0

    def _stats_meter(self, stats_type: str) -> Prodict:
        meters = Prodict()
        stats = self._stats_dict(stats_type)
        for key, _ in stats.items():
            meters[key] = AverageMeter()
        return meters

    def _get_lr(self, group: int = 0) -> float:
        return self.optimizer.param_groups[group]['lr']

    def _resume(self, path: str) -> None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f'No checkpoint found at {path}\n')

        # Preserve Adam's CPU scalar step counters. load_state_dict moves moment
        # tensors to parameter devices; mapping the whole checkpoint to CUDA
        # changes the non-capturable optimizer's scalar state on resume.
        checkpoint = torch.load(path, map_location='cpu')
        assert_checkpoint_hillshade_geometry(getattr(self, 'hillshade_geometry', None), checkpoint)
        assert_run_protocol(getattr(self, 'run_protocol', None), checkpoint)
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict'] is not None:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if (
            self.scheduler is not None
            and self.args.get('load_scheduler_state_dict', True)
            and 'scheduler_state_dict' in checkpoint
            and checkpoint['scheduler_state_dict'] is not None
        ):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.epoch = int(checkpoint.get('epoch', -1)) + 1
        self.iter = int(checkpoint.get('iter', 0))
        self.optimizer_step = int(checkpoint.get('optimizer_step', 0))
        self.best_loss = float(checkpoint.get('best_loss', self.best_loss))
        self.best_monitor_name = str(checkpoint.get('best_monitor_name', self.best_monitor_name))
        self.epoch_best_loss = checkpoint.get('best_epoch', checkpoint.get('epoch', self.epoch_best_loss))
        if self.ema_enabled and checkpoint.get('ema_state_dict', None) is not None:
            self.ema.load_state_dict(checkpoint['ema_state_dict'])
        elif self.ema_enabled and self.ema is not None:
            self.ema.copy_from(self.model)
        self.no_improve_epochs = int(checkpoint.get('no_improve_epochs', 0))
        if checkpoint.get('rng_state') is not None:
            restore_rng(checkpoint['rng_state'])

        self.logger.info('\nRestoring training state from checkpoint: %s', path)
        self.logger.info(
            'Resume state: next_epoch=%d, iter=%d, optimizer_step=%d, best_loss=%.6f, best_epoch=%s',
            self.epoch,
            self.iter,
            self.optimizer_step,
            self.best_loss,
            str(self.epoch_best_loss),
        )

    def _log_iter_epoch(self) -> None:
        if self.use_wandb:
            wandb.log({'epoch': self.epoch}, step=self.iter)
        else:
            self.writer.add_scalar('epoch', self.epoch, self.iter)

    def _log_learning_rate(self) -> None:
        if self.use_wandb:
            wandb.log({'log_lr': np.log10(self._get_lr()), 'epoch': self.epoch}, step=self.iter)
        else:
            self.writer.add_scalar('log_lr', np.log10(self._get_lr()), self.epoch)

    def _stats_dict(self, stats_type: str) -> Prodict:
        stats = Prodict()
        if stats_type == 'metrics':
            masked_metrics = self.args.metrics.masked_metrics
            for key, value in self.args.metrics.items():
                if key == 'masked_metrics':
                    pass
                elif value:
                    if masked_metrics and key != 'ssim':
                        stats[f'masked_{key}'] = np.inf
                    else:
                        stats[key] = np.inf
        elif stats_type == 'loss':
            for key, value in self.args.loss.items():
                if value and isinstance(value, bool):
                    stats[key] = np.inf
            stats.total_loss = np.inf
            if self.temporal_objective is not None:
                for key in ('imputation_mse', 'observed_mse', 'slope_loss', 'curvature_loss', 'valid_slope_values', 'valid_curvature_values'):
                    stats[key] = np.inf
            if self.tv_objective is not None:
                for key in ('base_loss', 'tv_loss_per_day', 'tv_weighted', 'valid_tv_values'):
                    stats[key] = np.inf
        return stats

    def _save_checkpoint(self, filepath: str) -> None:
        state = {
            'epoch': self.epoch,
            'iter': self.iter,
            'optimizer_step': self.optimizer_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
            'best_epoch': self.epoch_best_loss,
            'best_monitor_name': self.best_monitor_name,
            'hillshade_geometry': getattr(self, 'hillshade_geometry', None),
            'run_protocol': getattr(self, 'run_protocol', None),
            'rng_state': capture_rng(),
            'no_improve_epochs': getattr(self, 'no_improve_epochs', 0),
        }
        if self.ema_enabled and self.ema is not None:
            state['ema_state_dict'] = self.ema.state_dict()
            state['ema_decay'] = self.ema_decay
            state['ema_use_for_eval'] = self.ema_use_for_eval
        if self.scheduler is not None:
            state['scheduler_state_dict'] = self.scheduler.state_dict()
        temporary = str(filepath) + '.tmp'
        torch.save(state, temporary)
        os.replace(temporary, filepath)

    def _log_stats_meter(self, phase: str) -> None:
        if self.use_wandb:
            if phase == 'train':
                wandb.log({'train_losses/' + k: v.avg for k, v in self.train_stats.items()}, step=self.iter)
            else:
                stats = {'val_losses/' + k: v.avg for k, v in self.val_stats.items()}
                stats['epoch'] = self.epoch
                wandb.log(stats, step=self.iter)
        else:
            if phase == 'train':
                for k, v in self.train_stats.items():
                    self.writer.add_scalar('train_losses/' + k, v.avg, self.iter)
            else:
                for k, v in self.val_stats.items():
                    self.writer.add_scalar('val_losses/' + k, v.avg, self.iter)

    def _get_eval_model(self):
        if self.ema_enabled and self.ema_use_for_eval and self.ema is not None:
            return self.ema.module
        return self.model

    def _select_monitor(self, train_loss: float, val_loss: Optional[float]) -> Tuple[str, float]:
        if getattr(self, 'reconstruction_selection', False):
            if val_loss is None or not np.isfinite(val_loss):
                raise ValueError('Unified selection requires finite full-sequence validation RMSE every epoch')
            return 'val_masked_rmse', float(val_loss)
        if self.early_stopping_monitor == 'train_loss':
            return 'train_loss', float(train_loss)
        if self.early_stopping_monitor == 'val_loss':
            if val_loss is not None:
                return 'val_loss', float(val_loss)
            return 'train_loss', float(train_loss)
        if val_loss is not None:
            return 'val_loss', float(val_loss)
        return 'train_loss', float(train_loss)

    def _update_best_and_early_stop(self, monitor_name: str, monitor_value: float) -> None:
        improved = float(monitor_value) < (self.best_loss - self.early_stopping_min_delta)
        if improved:
            self.best_loss = float(monitor_value)
            self.best_monitor_name = monitor_name
            self.epoch_best_loss = self.epoch
            self.no_improve_epochs = 0
            self._save_checkpoint(self.args.path_model_best)
            return

        if self.early_stopping_enabled:
            self.no_improve_epochs += 1
            self.logger.info(
                'EarlyStopping:\tno_improve_epochs: %d/%d\tmonitor: %s\tbest_loss: %.6f\tcurrent_loss: %.6f',
                self.no_improve_epochs,
                self.early_stopping_patience,
                monitor_name,
                self.best_loss,
                float(monitor_value),
            )
            if self.no_improve_epochs >= self.early_stopping_patience:
                self.stop_training = True
                self.early_stop_reason = (
                    f'no improvement for {self.no_improve_epochs} consecutive epochs '
                    f'(monitor={monitor_name}, patience={self.early_stopping_patience}, '
                    f'min_delta={self.early_stopping_min_delta})'
                )

    def _maybe_update_ema(self) -> None:
        if not self.ema_enabled or self.ema is None:
            return
        if self.optimizer_step <= self.ema_update_after_step:
            self.ema.copy_from(self.model)
            return
        if ((self.optimizer_step - self.ema_update_after_step) % self.ema_update_every) != 0:
            return
        self.ema.update(self.model)

    def train(self) -> None:
        if self.use_wandb and self.args.get('log_gradients', False):
            wandb.watch(self.model, log='all')

        self.logger.info('\nStart training...\n')
        start_time = time.time()
        epoch_durations = []

        with tqdm(range(self.epoch, self.args.num_epochs), leave=True) as tnr:
            tnr.set_description("Epoch")
            tnr.set_postfix(epoch=self.epoch, training_loss=np.nan)
            for _ in tnr:
                epoch_start_time = time.time()
                if self.scheduler is not None:
                    self._log_learning_rate()

                current_train_loss = self.train_epoch(tnr)

                current_val_loss = None
                val_every_n_epochs = max(1, int(getattr(self.args, 'val_every_n_epochs', 1) or 1))
                if self.dataloader['val'] is not None and ((self.epoch + 1) % val_every_n_epochs == 0):
                    current_val_loss = self.validate_epoch(tnr)

                monitor_name, monitor_value = self._select_monitor(current_train_loss, current_val_loss)
                self._update_best_and_early_stop(monitor_name, monitor_value)

                if self.scheduler is not None:
                    self._log_learning_rate()
                    if self.scheduler.__class__.__name__ == 'ReduceLROnPlateau':
                        self.scheduler.step(monitor_value)
                    else:
                        self.scheduler.step()

                # Save after scheduler.step so the checkpoint is a complete epoch boundary.
                if self.epoch_best_loss == self.epoch:
                    self._save_checkpoint(self.args.path_model_best)
                self._save_checkpoint(self.args.path_model_last)
                progress = {'completed_epochs': self.epoch + 1, 'total_epochs': self.args.num_epochs,
                            'iteration': self.iter, 'optimizer_step': self.optimizer_step,
                            'train_loss': current_train_loss, 'validation_loss': current_val_loss,
                            'best_validation_loss': self.best_loss, 'best_epoch': int(self.epoch_best_loss) + 1,
                            'learning_rate_next_epoch': self._get_lr(), 'precision': getattr(self, 'precision', 'fp32')}
                if getattr(self, 'reconstruction_selection', False):
                    progress.update(selection_monitor=monitor_name, validation_masked_rmse=current_val_loss,
                                    best_validation_masked_rmse=self.best_loss,
                                    validation_support=getattr(self, 'last_validation_report', None),
                                    train_support=getattr(self, 'last_train_support', None))
                path = os.path.join(self.args.save_dir, 'progress.json')
                with open(path + '.tmp', 'w', encoding='utf-8') as stream:
                    json.dump(progress, stream, indent=2)
                os.replace(path + '.tmp', path)

                if (self.epoch + 1) % self.args.checkpoint_every_n_epochs == 0:
                    name = 'Model_after_' + str(self.epoch + 1) + '_epochs.pth'
                    self._save_checkpoint(os.path.join(self.args.checkpoint_dir, name))

                self.epoch += 1
                epoch_time = time.time() - epoch_start_time
                epoch_durations.append(epoch_time)
                elapsed_time = time.time() - start_time
                avg_epoch_time = sum(epoch_durations) / len(epoch_durations)
                remaining_epochs = max(self.args.num_epochs - self.epoch, 0)
                eta_time = avg_epoch_time * remaining_epochs

                self.logger.info(
                    'Time:\tEpoch: %d/%d\tepoch_time: %s\telapsed: %s\teta: %s',
                    self.epoch,
                    self.args.num_epochs,
                    format_duration(epoch_time),
                    format_duration(elapsed_time),
                    format_duration(eta_time),
                )

                if self.stop_training:
                    break

        time_elapsed = int(time.time() - start_time)
        self.logger.info('\n\nTraining finished!\nTraining time: %dd %dh %dm %ds' % seconds_to_dd_hh_mm_ss(time_elapsed))
        if self.stop_training and self.max_train_iters > 0:
            self.logger.info('Training stopped early after reaching max_train_iters=%d', self.max_train_iters)
        elif self.stop_training and self.early_stop_reason is not None:
            self.logger.info('Training stopped early: %s', self.early_stop_reason)
        self.logger.info('\nBest model at epoch: %d', self.epoch_best_loss)
        self.logger.info('Best monitor: %s', self.best_monitor_name)
        self.logger.info('Best monitored loss: %.4f', self.best_loss)

        # The epoch-boundary latest checkpoint above already contains epoch=num_epochs-1.

        if self.use_wandb:
            wandb.finish()

    def train_epoch(self, tnr=None) -> float:
        if getattr(self, 'valid_pixel_supervision', False):
            return self._train_epoch_valid_support(tnr)
        self.train_stats = self._stats_meter(stats_type='loss')
        self.model.train()

        for param in self.model.parameters():
            param.grad = None

        with tqdm(self.dataloader['train'], leave=False) as tnr_train:
            tnr_train.set_description("Training")
            tnr_train.set_postfix(epoch=self.epoch, training_loss=np.nan, best_loss=self.best_loss)

            for i, batch in enumerate(tnr_train):
                self._log_iter_epoch()
                loss = self._compute_batch_loss(batch, model=self.model)
                loss_dict = Prodict()
                loss_dict.l1_loss_occluded_input_pixels = loss.detach().item()
                loss_dict.total_loss = loss_dict.l1_loss_occluded_input_pixels
                loss_dict.update(self.last_loss_terms)

                for key, value in loss_dict.items():
                    self.train_stats[key].update(value)

                loss = loss / self.args.accum_iter
                loss.backward()

                if not all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None):
                    raise FloatingPointError(f'Non-finite gradient at epoch={self.epoch}, iter={self.iter}')

                if ((i + 1) % self.args.accum_iter == 0) or (i + 1 == len(self.dataloader['train'])):
                    if getattr(self.args, 'gradient_clip_norm', False) and self.args.gradient_clip_norm > 0.:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.gradient_clip_norm)
                    elif getattr(self.args, 'gradient_clip_value', False) and self.args.gradient_clip_value > 0.:
                        torch.nn.utils.clip_grad_value_(self.model.parameters(), self.args.gradient_clip_value)

                    self.optimizer.step()
                    self.optimizer_step += 1
                    self._maybe_update_ema()

                    for param in self.model.parameters():
                        param.grad = None

                self.iter += 1
                if self.max_train_iters > 0 and self.iter >= self.max_train_iters:
                    self.stop_training = True
                    break

            current_train_loss = self.train_stats.total_loss.avg
            tnr_train.set_postfix(epoch=self.epoch, training_loss=current_train_loss)

            if tnr is not None:
                tnr.set_postfix(epoch=self.epoch, training_loss=current_train_loss, best_loss=self.best_loss)

            self.logger.info(
                (f'Train:\tEpoch: {self.epoch}\t' + f'learning rate: {self._get_lr():.8f}\t' +
                 ''.join([f'{k}: {v.avg:.6f}\t' for k, v in self.train_stats.items()]))
            )
            self._log_stats_meter(phase='train')

            for key in self.train_stats:
                self.train_stats[key].reset()

            return float(current_train_loss)

    def validate_epoch(self, tnr=None) -> Optional[float]:
        if self.dataloader['val'] is None:
            return None

        if getattr(self, 'reconstruction_selection', False):
            with validation_random_state(self.args.get('validation_seed', 19)):
                report = reconstruction_validation(
                    self._get_eval_model(), self.dataloader['val'], device=self.device,
                    temporal_window=int(self.args.data.max_seq_length),
                    prediction_type=self.args.prediction_type, rescaled=bool(self.args.data.rescale),
                    seed=int(self.args.get('validation_seed', 19)))
            self.last_validation_report = report
            self.logger.info('Val FP32 EMA full sequence: epoch=%d rmse=%.9f values=%d patches=%d',
                             self.epoch + 1, report['rmse'], report['count'], report['patches'])
            self.writer.add_scalar('validation/masked_rmse', report['rmse'], self.epoch)
            self.model.train()
            return report['rmse']

        self.val_stats = self._stats_meter(stats_type='loss')
        eval_model = self._get_eval_model()
        self.model.eval()
        if self.ema is not None:
            self.ema.module.eval()

        with torch.no_grad(), validation_random_state(self.args.get('validation_seed')):
            with tqdm(self.dataloader['val'], leave=False) as tnr_val:
                tnr_val.set_description("Validation")
                for batch in tnr_val:
                    loss = self._compute_batch_loss(batch, model=eval_model)
                    loss_dict = Prodict()
                    loss_dict.l1_loss_occluded_input_pixels = loss.detach().item()
                    loss_dict.total_loss = loss_dict.l1_loss_occluded_input_pixels
                    loss_dict.update(self.last_loss_terms)
                    for key, value in loss_dict.items():
                        self.val_stats[key].update(value)

        current_val_loss = self.val_stats.total_loss.avg
        self.logger.info(
            'Val:\tEpoch: %d\t%s',
            self.epoch,
            ''.join([f'{k}: {v.avg:.6f}\t' for k, v in self.val_stats.items()])
        )
        self._log_stats_meter(phase='val')

        if tnr is not None:
            tnr.set_postfix(
                epoch=self.epoch,
                training_loss=np.nan,
                val_loss=current_val_loss,
                best_loss=self.best_loss,
            )

        self.model.train()
        return float(current_val_loss)

    def _compute_batch_loss(self, batch: Dict[str, Any], model=None) -> Tensor:
        batch = to_device(batch, self.device)
        y_0 = batch['y']
        mask = batch['masks']
        date = batch['position_days']
        cond = batch['cond']

        if self.CTHW:
            y_0 = y_0.permute(0, 2, 1, 3, 4)
            mask = mask.permute(0, 2, 1, 3, 4)

        noise = torch.randn(y_0.shape, device=y_0.device)
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (y_0.shape[0],),
            device=y_0.device,
        ).long()
        noisy_images = self.noise_scheduler.add_noise(y_0, noise, timesteps)

        active_model = self.model if model is None else model
        model_kwargs = {}
        underlying = getattr(active_model, 'module', active_model)
        if getattr(underlying, 'requires_query_dates', False):
            if 'position_days_raw' not in batch:
                raise ValueError('Time-query branch requires raw dates during training')
            model_kwargs = {'query_dates': batch['position_days_raw'],
                            'sequence_valid': batch.get('sequence_valid')}
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=getattr(self, 'precision', 'fp32') == 'bf16'):
            pred_hat = active_model(noisy_images * mask + (1. - mask) * y_0, timesteps, date=date, cond=cond, **model_kwargs)
        pred_hat = pred_hat.float()
        self.last_loss_terms = {}
        if getattr(self, 'valid_pixel_supervision', False):
            target, support = target_and_support(batch, rescaled=bool(self.args.data.rescale))
            prediction = (pred_hat + 1) / 2 if bool(self.args.data.rescale) else pred_hat
            loss, self.last_support_count = supported_mse(prediction, target, support)
        elif self.temporal_objective is None:
            loss = self.loss_fn(mask * y_0, mask * pred_hat)
        else:
            if 'position_days_raw' not in batch:
                raise ValueError('Temporal loss requires position_days_raw, not rounded model dates')
            temporal_pred = pred_hat.permute(0, 2, 1, 3, 4) if self.CTHW else pred_hat
            temporal_target = y_0.permute(0, 2, 1, 3, 4) if self.CTHW else y_0
            temporal_mask = mask.permute(0, 2, 1, 3, 4) if self.CTHW else mask
            loss, terms = self.temporal_objective(
                temporal_pred, temporal_target, temporal_mask,
                batch['position_days_raw'], batch.get('cloud_mask'), batch.get('sequence_valid'),
                rescaled=bool(self.args.data.rescale),
            )
            self.last_loss_terms = {key: float(value.detach()) for key, value in terms.items()}
        tv_objective = getattr(self, 'tv_objective', None)
        if tv_objective is not None:
            if 'position_days_raw' not in batch:
                raise ValueError('TV requires raw elapsed dates, not rounded model dates')
            tv_pred = pred_hat.permute(0, 2, 1, 3, 4) if self.CTHW else pred_hat
            tv_target = y_0.permute(0, 2, 1, 3, 4) if self.CTHW else y_0
            tv_mask = mask.permute(0, 2, 1, 3, 4) if self.CTHW else mask
            penalty, terms = tv_objective(
                tv_pred, tv_target, tv_mask, batch['position_days_raw'],
                batch.get('cloud_mask'), batch.get('sequence_valid'),
                rescaled=bool(self.args.data.rescale),
            )
            self.last_loss_terms['base_loss'] = float(loss.detach())
            if tv_objective.weight > 0:
                loss = loss + penalty
            self.last_loss_terms.update({key: float(value.detach()) for key, value in terms.items()})
            self.last_loss_terms['total_loss'] = float(loss.detach())
        if not torch.isfinite(loss).all():
            sample_idx = batch.get("sample_index", None)
            raise FloatingPointError(
                "Non-finite loss detected. This usually means some input contains NaN/Inf "
                f"(e.g., DEM/hillshade). sample_index={sample_idx}"
            )
        return loss

    def inference_one_batch(self, batch: Dict[str, Any]) -> Tensor:
        return self._compute_batch_loss(batch, model=self.model)

    def _train_epoch_valid_support(self, tnr=None):
        """Pool valid band values across each accumulation group, not batch means."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_sse, total_count, skipped_groups = 0., 0, 0
        iterator = iter(self.dataloader['train'])
        with tqdm(total=len(self.dataloader['train']), leave=False, desc='Training valid pixels') as bar:
            while True:
                group = []
                for _ in range(int(self.args.accum_iter)):
                    if self.max_train_iters > 0 and self.iter + len(group) >= self.max_train_iters:
                        break
                    try:
                        group.append(next(iterator))
                    except StopIteration:
                        break
                if not group:
                    break
                counts = []
                for batch in group:
                    target, support = target_and_support(batch, rescaled=bool(self.args.data.rescale))
                    counts.append(int(support.sum()) * target.shape[2])
                group_count = sum(counts)
                if not group_count:
                    skipped_groups += 1
                for batch, count in zip(group, counts):
                    if count:
                        self._log_iter_epoch()
                        loss = self._compute_batch_loss(batch)
                        if self.last_support_count != count:
                            raise RuntimeError('CPU and GPU eligible-pixel counts disagree')
                        (loss * (count / group_count)).backward()
                        total_sse += float(loss.detach()) * count
                        total_count += count
                    self.iter += 1
                    bar.update(1)
                if group_count:
                    gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
                    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                        raise FloatingPointError(f'Invalid gradients at epoch={self.epoch}, iter={self.iter}')
                    if self.args.get('gradient_clip_norm', 0) > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.gradient_clip_norm)
                    elif self.args.get('gradient_clip_value', 0) > 0:
                        torch.nn.utils.clip_grad_value_(self.model.parameters(), self.args.gradient_clip_value)
                    self.optimizer.step()
                    self.optimizer_step += 1
                    self._maybe_update_ema()
                    self.optimizer.zero_grad(set_to_none=True)
                if self.max_train_iters > 0 and self.iter >= self.max_train_iters:
                    self.stop_training = True
                    break
        if not total_count:
            raise ValueError('Training epoch has no eligible pixels')
        mse = total_sse / total_count
        self.last_train_support = {'count': total_count, 'sse': total_sse, 'mse': mse,
                                   'rmse': float(np.sqrt(mse)), 'skipped_empty_groups': skipped_groups}
        self.logger.info('Train valid pixels: epoch=%d mse=%.9f values=%d skipped_groups=%d',
                         self.epoch + 1, mse, total_count, skipped_groups)
        self.writer.add_scalar('train/eligible_mse', mse, self.epoch)
        return mse

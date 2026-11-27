"""Prepare and optionally train corrected-v2 DiT-HS with disjoint folds.

Default action validates inputs and writes a reproducible protocol; training
starts only with --train. Raw imagery and existing masks/checkpoints stay intact.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(config, protocol_dir):
    import numpy as np
    from lib.topo_utils import parse_hillshade_config, dem_grid_north_azimuth
    root = Path(str(config.data.root)).resolve()
    hs = parse_hillshade_config(config.data.hillshade)
    if hs.algorithm_version != 'corrected_v2' or not hs.dynamic or hs.on_missing != 'error' or not hs.dem_grid_manifest:
        raise ValueError('Require corrected_v2, dynamic=true, on_missing=error, and a DEM grid manifest')
    train_folds = list(config.data.folds)
    val_folds = list(config.data.val_folds)
    test_folds = list(config.release_protocol.test_folds)
    if not train_folds or not val_folds or not test_folds:
        raise ValueError('Training, validation and test roles must all be nonempty')
    if set(train_folds) & set(val_folds) or set(train_folds) & set(test_folds) or set(val_folds) & set(test_folds):
        raise ValueError('Train, validation and test folds must be disjoint')
    if list(config.data.normalization_folds) != train_folds:
        raise ValueError('Normalization folds must exactly match training folds')
    meta = json.loads((root / 'metadata.geojson').read_text(encoding='utf-8-sig'))
    items = sorted((f['properties'] for f in meta['features']), key=lambda x: int(x['ID_PATCH']))
    bad = json.loads((root / 'bad_frames.json').read_text(encoding='utf-8-sig'))
    out = Path(protocol_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    mask_dir = out / 'fixed_masks'
    mask_dir.mkdir(exist_ok=True)
    files, mask_rows, split_rows = {}, [], []
    grouped = {sensor: defaultdict(list) for sensor in config.data.sats}
    for item in items:
        pid, fold = int(item['ID_PATCH']), int(item['Fold'])
        if fold not in train_folds + val_folds + test_folds:
            raise ValueError(f'Patch {pid} fold {fold} has no declared role')
        role = 'train' if fold in train_folds else ('validation' if fold in val_folds else 'test')
        split_rows.append({'patch': pid, 'fold': fold, 'role': role})
        dem = Path(str(config.data.hillshade.dem_dir)) / f'dem_{pid}.npy'
        shape = tuple(np.load(dem, mmap_mode='r').shape[-2:])
        dem_grid_north_azimuth(hs, pid, shape)
        for sensor in grouped:
            path = root / f'DATA_{sensor}' / f'{sensor}_{pid}.npy'
            digest = sha(path)
            files[path.relative_to(root).as_posix()] = digest
            grouped[sensor][digest].append((pid, role))
        if fold not in val_folds + test_folds:
            continue
        target = mask_dir / f'{pid}.npy'
        if fold in test_folds:
            source = root / 'SYN_MASKS_gen' / f'{pid}.npy'
            if target.exists() and sha(target) != sha(source):
                raise ValueError(f'Existing fixed test mask differs for patch {pid}')
            if not target.exists():
                shutil.copy2(source, target)
            note = 'Existing archived test mask, byte-for-byte unchanged'
        else:
            pool = np.load(root / 'REAL_MASKS' / f'{pid}.npy')
            keep = np.array([i for i in range(len(pool)) if i not in set(bad[str(pid)])])
            rng = np.random.default_rng(np.random.SeedSequence([19, pid]))
            candidate = np.zeros(pool.shape, dtype='uint8')
            if len(keep) > 1:
                count = min(len(keep)-1, int(round(len(keep)*.5)))
                destinations = rng.choice(keep[1:], count, replace=False)
                sources = rng.integers(0, len(pool), count)
                candidate[destinations] = (pool[sources] > 0).astype('uint8')
            if target.exists():
                if not np.array_equal(np.load(target), candidate):
                    raise ValueError(f'Existing validation mask differs for patch {pid}')
            else:
                np.save(target, candidate)
            note = 'New fixed validation mask: seed=(19,patch), half retained dates, first retained date observed; no model predictions used'
        mask_rows.append({'patch': pid, 'role': role, 'sha256': sha(target), 'rule': note})
        print(json.dumps({'preparing_patch': pid, 'role': role}), flush=True)
    collisions = []
    for sensor, by_hash in grouped.items():
        for digest, rows in by_hash.items():
            if len({r for _, r in rows}) > 1:
                collisions.append({'sensor': sensor, 'sha256': digest, 'patches_and_roles': rows})
    if collisions:
        (out / 'duplicate_failure.json').write_text(json.dumps(collisions, indent=2), encoding='utf-8')
        raise ValueError('Identical sensor files cross train/validation/test roles')
    manifest = {'version': 2, 'hillshade': 'corrected_v2',
                'sensors': list(grouped),
                'train_folds': train_folds, 'validation_folds': val_folds, 'test_folds': test_folds,
                'file_duplicate_audit': 'Configured sensors rehashed; no cross-role exact-file duplicates',
                'spatial_independence': 'not established by file hashing; inspect spatial buffers before final spatial-generalization claims',
                'splits': split_rows, 'sensor_sha256': files, 'fixed_masks': mask_rows,
                'test_metrics_computed': False, 'training_started': False}
    (out / 'protocol_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    config.data.fixed_mask_dir = str(mask_dir)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/config_WANGLANG_corrected_independent_20261113.yaml')
    parser.add_argument('--protocol-dir', default='data_protocols/wanglang_corrected_20261113')
    parser.add_argument('--save-dir', default='results/corrected_independent_20261113')
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    import torch
    from omegaconf import OmegaConf
    from lib import config_utils, data_utils, utils
    custom = config_utils.read_config(args.config)
    cfg = OmegaConf.merge(config_utils.read_config('configs/default_train.yaml'), custom)
    utils.set_seed(int(cfg.misc.random_seed))
    prepare(cfg, args.protocol_dir)
    cfg.misc.run_mode = 'train'
    train = data_utils.get_dataloader(cfg, 'train', pin_memory=False, drop_last=False)
    vc = deepcopy(cfg)
    vc.data.split = 'test'
    vc.data.folds = list(cfg.data.val_folds)
    vc.data.max_seq_length = None
    vc.misc.run_mode = 'val'
    vc.misc.pad_to_seq_length = None
    vc.misc.val_batch_size = 1
    val = data_utils.get_dataloader(vc, 'val', pin_memory=False, drop_last=False)
    check = {'train_patches': len(train.dataset), 'validation_patches': len(val.dataset),
             'validation_batch_size': 1, 'validation_full_sequence': True,
             'test_metrics_computed': False, 'training_started': bool(args.train)}
    for label, loader in [('train', train), ('validation', val)]:
        batch = next(iter(loader))
        for key in ['x', 'y', 'cond', 'hillshade']:
            if not torch.isfinite(batch[key]).all():
                raise FloatingPointError(f'Nonfinite {label} {key}')
        check[label+'_shape'] = list(batch['y'].shape)
    out = Path(args.protocol_dir)
    config_utils.write_config(cfg, str(out / 'prepared_runtime.yaml'))
    (out / 'preflight.json').write_text(json.dumps(check, indent=2), encoding='utf-8')
    print(json.dumps(check, indent=2), flush=True)
    if not args.train:
        return
    from diffusers import DDIMScheduler
    from lib.logger import prepare_logger
    cfg.output.output_directory = args.save_dir
    cfg.output.experiment_folder = utils.create_output_directory(cfg)
    cfg.output.checkpoint_dir = str(Path(cfg.output.experiment_folder) / 'checkpoints')
    Path(cfg.output.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    cfg.training_settings.run_protocol = {
        'version': 3, 'support_version': 'clear_observed_occluded_v1',
        'selection_version': 'full_sequence_fp32_ema_pooled_rmse_v1',
        'protocol_manifest_sha256': sha(out / 'protocol_manifest.json'),
        'train_folds': list(cfg.data.folds), 'validation_folds': list(cfg.data.val_folds),
        'test_folds': list(cfg.release_protocol.test_folds), 'validation_test_reused': False,
        'hs': 'corrected_v2;physical_10m;aligned_grid;grid_north_conversion',
    }
    utils.set_seed(int(cfg.misc.random_seed))
    model, _ = utils.get_model(cfg, 10)
    logger = prepare_logger('root_logger', log_to_console=True,
                            log_file=str(Path(cfg.output.experiment_folder) / 'run.log'))
    opt = utils.get_optimizer(cfg, model, logger)
    sched = utils.get_scheduler(cfg, opt, len(train.dataset), logger)
    config_utils.write_config(cfg, str(Path(cfg.output.experiment_folder) / 'config.yaml'))
    trainer = utils.get_trainer(cfg, train, val, model, DDIMScheduler(num_train_timesteps=1000), opt, sched)
    trainer.train()


if __name__ == '__main__':
    main()

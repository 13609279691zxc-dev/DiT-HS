"""Evaluate DiT-HS on Wanglang using the trained configuration and fixed test masks."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def evaluate(args):
    import torch
    from lib import config_utils, data_utils, utils
    from lib.eval_tools_diffusion import Imputation
    from lib.reconstruction_support import SUPPORT_VERSION, target_and_support
    from lib.pooled_metrics import BANDS, Pooled

    if not torch.cuda.is_available():
        raise RuntimeError('Reconstruction evaluation requires a CUDA GPU.')
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'metrics.json').exists():
        raise FileExistsError('Choose a new output directory; metrics.json already exists.')
    cfg = config_utils.read_config(args.config)
    checkpoint_info = torch.load(args.checkpoint, map_location='cpu')
    ema_selected = checkpoint_info.get('ema_state_dict') is not None
    del checkpoint_info
    train_folds = list(cfg.data.get('folds') or [1, 2, 3, 4])
    test_folds = list(args.test_folds)
    if set(train_folds) & set(test_folds):
        raise ValueError('Requested evaluation folds overlap the declared training folds.')
    val_folds = cfg.data.get('val_folds')
    if val_folds is None and cfg.data.get('val_split') == 'test':
        val_folds = [5]
    reused = bool(set(val_folds or []) & set(test_folds))
    tc = deepcopy(cfg)
    tc.data.split = 'test'
    tc.data.folds = test_folds
    tc.data.max_seq_length = None
    tc.misc.run_mode = 'test'
    if args.dataset_root:
        tc.data.root = str(Path(args.dataset_root).resolve())
        if tc.data.hillshade.enabled:
            tc.data.hillshade.dem_dir = str(Path(tc.data.root) / 'DEM_grid10_v2')
    if args.dataset_root or not tc.data.fixed_mask_dir:
        tc.data.fixed_mask_dir = str(Path(tc.data.root) / 'SYN_MASKS_gen')
    if not Path(tc.data.fixed_mask_dir).is_dir():
        raise FileNotFoundError(f'Test masks are missing: {tc.data.fixed_mask_dir}')
    # All initializations and sampling use the same explicit seed.
    os.environ['DIFFUSION_SEED'] = str(args.seed)
    utils.set_seed(args.seed)
    ds = data_utils.get_dataset(tc, 'test')
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    imp = Imputation(args.config, method='SDT', checkpoint=args.checkpoint,
                     multigpus=False, num_inference_steps=args.steps,
                     ifDate=True, ifCond=True, generator=torch.manual_seed(args.seed),
                     num_channels=ds.num_channels)
    accum = Pooled()
    per_patch = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            batch, pred = imp.impute_sample(batch)
            target, support = target_and_support(batch, rescaled=bool(tc.data.rescale))
            pred, target = pred[0].float().clamp(0, 1), target[0].clamp(0, 1)
            support = support[0]
            if not torch.isfinite(pred).all():
                raise FloatingPointError('Nonfinite model prediction')
            accum.add(pred, target, support)
            error = (pred.double() - target.double()).permute(1, 0, 2, 3)[:, support]
            per_patch.append({'id': int(batch['sample_index'][0]),
                              'count': int(error.numel()),
                              'sse': float(error.square().sum())})
            if args.max_patches and index + 1 >= args.max_patches:
                break
    result = {
        'precision': 'fp32', 'ema': ema_selected, 'inference_steps': args.steps,
        'seed': args.seed, 'train_folds_declared': train_folds,
        'validation_folds_declared': list(val_folds or []), 'evaluation_folds': test_folds,
        'validation_test_reused': reused,
        'independent_test': False if reused else None,
        'independence_note': 'Disjoint fold IDs alone do not verify file or spatial independence.',
        'support_version': SUPPORT_VERSION,
        'optical_units': 'clip(DN,0,8000)/8000; not physical SR. Multiply by 0.8 for clipped DN/10000.',
        'band_order': BANDS,
        'data_root': tc.data.root,
        'fixed_mask_dir': tc.data.fixed_mask_dir,
        'patches': len(per_patch), 'dataset_patches': len(ds),
        'partial_evaluation': len(per_patch) != len(ds),
        'checkpoint_sha256': file_sha256(args.checkpoint),
        'config_sha256': file_sha256(args.config),
        'metrics': accum.report(), 'per_patch_sse': per_patch,
    }
    (output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    config_utils.write_config(tc, str(output / 'evaluation_config.yaml'))
    print(json.dumps({'patches': result['patches'], 'partial': result['partial_evaluation'],
                      'overall': result['metrics']['overall']}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataset-root', type=Path, help='Root of the extracted Wanglang dataset')
    parser.add_argument('--out', required=True)
    parser.add_argument('--test-folds', nargs='+', type=int, default=[5])
    parser.add_argument('--seed', type=int, default=19)
    parser.add_argument('--steps', type=int, default=1)
    parser.add_argument('--max-patches', type=int, default=0,
                        help='0 means all patches; a positive limit is clearly labeled partial.')
    arguments = parser.parse_args()
    if arguments.steps < 1 or arguments.max_patches < 0:
        parser.error('steps must be positive and max-patches must be nonnegative')
    evaluate(arguments)

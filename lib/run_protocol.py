"""Run identity and RNG serialization for guarded, reproducible epoch-boundary resume."""
import hashlib
import json
import random
import numpy as np
import torch


def protocol_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def assert_run_protocol(expected, checkpoint):
    if expected is not None and checkpoint.get('run_protocol') != expected:
        raise ValueError('Resume refused: data/code hashes, HS, precision, batch or training protocol differ')


def capture_rng():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda') and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])

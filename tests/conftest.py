"""
Shared pytest configuration.

Tests run from the repository root (the dataset loaders and dust3r use paths relative to it).
Datasets are looked up under data/, or under the folder given by the TWINST3R_DATA environment variable.
A test that needs a missing dataset, or a GPU that is not there, is skipped with the reason.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

DATA_ROOT = Path(os.environ.get('TWINST3R_DATA', ROOT / 'data'))

# location of each dataset, relative to DATA_ROOT (same layout as the training commands)
DATASET_DIRS = {
    'spring': 'spring',
    'tartanair': 'TartanAir',
    'dynamic_replica': 'dr_v2',
    'sintel_stereo': 'sintel_stereo/training',
    'kitti_stereo': 'kitti_stereo_2015/training',
}


def dataset_path(name):
    """Path of dataset `name`; skips the calling test if the folder does not exist."""
    path = DATA_ROOT / DATASET_DIRS[name]
    if not path.is_dir():
        pytest.skip(f'dataset {name!r} not found at {path} (set TWINST3R_DATA to change the data root)')
    return str(path)


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        pytest.skip('needs a CUDA device')


def build_stereo_training_dataset(name):
    """The three stereo training datasets, with the arguments used by the consistency tests."""
    from stereo.datasets.stereo_spring import StereoSpringDUSt3R
    from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
    from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
    if name == 'spring':
        return StereoSpringDUSt3R(dataset_location=dataset_path('spring'), dset='', frame_step=2,
                                  resolution=(512, 288), aug_crop=16, z_far=80)
    if name == 'tartanair':
        return StereoTartanAirDUSt3R(dataset_location=dataset_path('tartanair'), dset='Hard', frame_step=2,
                                     resolution=(512, 384), aug_crop=16)
    if name == 'dynamic_replica':
        return StereoDynamicReplicaDUSt3R(dataset_location=dataset_path('dynamic_replica'), dset='valid',
                                          frame_step=10, resolution=(512, 288), aug_crop=16, z_far=80)
    raise ValueError(name)


STEREO_TRAINING_DATASETS = ['spring', 'tartanair', 'dynamic_replica']

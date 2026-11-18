"""
The two views of a stereo sample must share the same intrinsics after augmentation.

StereoPairDataset (stereo/datasets/stereo_base.py) restores the random state before each view so that the crop
jitter and the focal augmentation are identical for the left and the right image. If K_left != K_right, the pair is
no longer rectified.
"""
import numpy as np
import pytest

from conftest import STEREO_TRAINING_DATASETS, build_stereo_training_dataset

N_PAIRS = 10
SEED = 0


@pytest.mark.data
@pytest.mark.parametrize('name', STEREO_TRAINING_DATASETS)
def test_left_right_intrinsics_are_equal(name):
    ds = build_stereo_training_dataset(name)
    rng = np.random.default_rng(SEED)
    for i in rng.choice(len(ds), size=min(N_PAIRS, len(ds)), replace=False):
        view_L, view_R = ds[int(i)][:2]
        K_L = np.asarray(view_L['camera_intrinsics'], dtype=np.float64)
        K_R = np.asarray(view_R['camera_intrinsics'], dtype=np.float64)
        assert np.allclose(K_L, K_R, atol=1e-6), f'{name} idx={i}: K_L != K_R\n{K_L}\n{K_R}'

"""
Overfitting sanity check for the temporal loss, same protocol as test_overfit_geo_stereo.py.

Temporal Spring pairs (SpringDUSt3R, no is_stereo flag) with the unmodified MonST3R loss
ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2). The loss must go down.
"""
import pytest

from conftest import dataset_path, require_cuda
from test_overfit_geo_stereo import overfit


@pytest.mark.gpu
@pytest.mark.data
@pytest.mark.slow
def test_overfit_temporal_spring():
    require_cuda()
    from dust3r.datasets.spring_dataset import SpringDUSt3R
    from dust3r.losses import ConfLoss, L21, Regr3D

    ds = SpringDUSt3R(dataset_location=dataset_path('spring'), dset='train', quick=True,
                      resolution=(512, 288), aug_crop=16, z_far=80)
    criterion = ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2)
    first, final = overfit(ds, criterion)
    print(f'[spring-temporal] initial={first:.4f} final={final:.4f} reduction={100 * (1 - final / first):.1f}%')
    assert final < first, f'loss did not decrease ({first:.4f} -> {final:.4f})'

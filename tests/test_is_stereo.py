"""
Stereo / temporal routing.

- every sample of a stereo dataset carries is_stereo=True, and no sample of a temporal dataset does;
- stereo.utils.dataset_mode rejects a dataset that mixes stereo and temporal samples.
"""
import random

import pytest

from conftest import dataset_path
from stereo.utils import dataset_mode


class _Leaf:
    def __init__(self, is_stereo):
        if is_stereo is not None:
            self.is_stereo = is_stereo


class _Mix:
    def __init__(self, *datasets):
        self.datasets = datasets


def test_dataset_mode_single_mode():
    assert dataset_mode(_Mix(_Leaf(True), _Leaf(True)), 'stereo') is True
    assert dataset_mode(_Mix(_Leaf(None), _Leaf(False)), 'temporal') is False


def test_dataset_mode_rejects_mix():
    with pytest.raises(AssertionError):
        dataset_mode(_Mix(_Leaf(True), _Leaf(None)), 'mix')


def _build(name):
    from stereo.datasets.stereo_spring import StereoSpringDUSt3R
    from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
    from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
    from dust3r.datasets.spring_dataset import SpringDUSt3R
    if name == 'stereo_spring':
        return StereoSpringDUSt3R(dataset_location=dataset_path('spring'), dset='train', quick=True,
                                  resolution=(512, 288), aug_crop=16, z_far=80)
    if name == 'stereo_tartanair':
        return StereoTartanAirDUSt3R(dataset_location=dataset_path('tartanair'), dset='Hard', quick=True,
                                     resolution=(512, 384), aug_crop=16)
    if name == 'stereo_dynamic_replica':
        return StereoDynamicReplicaDUSt3R(dataset_location=dataset_path('dynamic_replica'), dset='valid',
                                          quick=True, resolution=(512, 288), aug_crop=16, z_far=80)
    if name == 'temporal_spring':
        return SpringDUSt3R(dataset_location=dataset_path('spring'), dset='train', quick=True,
                            resolution=(512, 288), aug_crop=16, z_far=80)
    raise ValueError(name)


@pytest.mark.data
@pytest.mark.parametrize('name, expected', [
    ('stereo_spring', True),
    ('stereo_tartanair', True),
    ('stereo_dynamic_replica', True),
    ('temporal_spring', False),
])
def test_samples_carry_mode_flag(name, expected, n=20):
    ds = _build(name)
    ds.set_epoch(0)
    for i in random.Random(0).sample(range(len(ds)), min(n, len(ds))):
        views = ds[i]
        assert all(bool(v.get('is_stereo', False)) is expected for v in views), (name, i)


@pytest.mark.data
def test_real_mix_is_rejected():
    mixed = _build('stereo_spring') + _build('temporal_spring')
    with pytest.raises(AssertionError):
        dataset_mode(mixed, 'mix')

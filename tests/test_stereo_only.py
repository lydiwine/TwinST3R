"""
stereo.utils.assert_stereo_only, the check launch_stereo.py applies to every train / test dataset.
No data, no GPU: fake datasets with the attributes the check reads (is_stereo, .datasets, .dataset).
"""
import pytest

from stereo.utils import assert_stereo_only


class _Leaf:
    def __init__(self, is_stereo=None):
        if is_stereo is not None:
            self.is_stereo = is_stereo


class _Mix:          # like a sum of datasets: A + B
    def __init__(self, *datasets):
        self.datasets = datasets


class _Resized:      # like N @ A
    def __init__(self, dataset):
        self.dataset = dataset


def test_stereo_datasets_are_accepted():
    assert_stereo_only(_Mix(_Resized(_Leaf(True)), _Resized(_Leaf(True))), 'train')


@pytest.mark.parametrize('dataset', [
    _Leaf(),                                         # temporal dataset (no is_stereo attribute)
    _Leaf(False),
    _Mix(_Resized(_Leaf(True)), _Resized(_Leaf())),  # stereo + temporal
])
def test_non_stereo_datasets_are_rejected(dataset):
    with pytest.raises(ValueError):
        assert_stereo_only(dataset, 'train')

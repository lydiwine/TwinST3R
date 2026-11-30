"""
stereo.utils.assert_dataset_mode, the check launch_twinst3r.py applies to every train / test dataset.
No data, no GPU: fake datasets with the attributes the check reads (is_stereo, .datasets, .dataset).
"""
import pytest

from stereo.utils import assert_dataset_mode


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


STEREO = _Mix(_Resized(_Leaf(True)), _Resized(_Leaf(True)))
TEMPORAL = _Mix(_Resized(_Leaf()), _Resized(_Leaf(False)))
MIXED = _Mix(_Resized(_Leaf(True)), _Resized(_Leaf()))


def test_matching_mode_is_accepted():
    assert_dataset_mode(STEREO, 'train', stereo=True)
    assert_dataset_mode(TEMPORAL, 'train', stereo=False)


@pytest.mark.parametrize('dataset, stereo', [
    (TEMPORAL, True),
    (STEREO, False),
    (MIXED, True),
    (MIXED, False),
])
def test_other_or_mixed_mode_is_rejected(dataset, stereo):
    with pytest.raises(ValueError):
        assert_dataset_mode(dataset, 'train', stereo=stereo)

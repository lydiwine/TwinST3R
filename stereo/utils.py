import torch
import torch


def iter_leaf_datasets(ds):
    if hasattr(ds, 'datasets'):
        for d in ds.datasets:
            yield from iter_leaf_datasets(d)
    elif hasattr(ds, 'dataset'):
        yield from iter_leaf_datasets(ds.dataset)
    else:
        yield ds

def dataset_mode(ds, name):
    flags = {getattr(d, 'is_stereo', False) for d in iter_leaf_datasets(ds)}
    assert len(flags) == 1, f"{name}: mélange stéréo/temporel interdit ({flags})"
    return flags.pop()

def batch_is_stereo(views):
    f = views[0].get('is_stereo', None)
    if f is None:
        return False
    f = torch.as_tensor(f)
    assert f.all() or not f.any(), "batch mixte"
    return bool(f.all())


def assert_stereo_only(dataset, name):
    """Raises ValueError unless every leaf dataset of `dataset` is a stereo dataset (is_stereo = True).

    Used by launch_stereo.py on every train / test dataset, before the first iteration: a stereo run
    that also received a temporal dataset would mix metric and normalized supervision.
    """
    flags = {getattr(d, 'is_stereo', False) for d in iter_leaf_datasets(dataset)}
    if flags != {True}:
        raise ValueError(f'{name}: launch_stereo.py only accepts stereo datasets (Stereo*DUSt3R classes); '
                         'use launch_temporal.py for temporal runs')

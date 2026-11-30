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
    assert len(flags) == 1, f"{name}: stereo / temporal mix not allowed ({flags})"
    return flags.pop()

def batch_is_stereo(views):
    f = views[0].get('is_stereo', None)
    if f is None:
        return False
    f = torch.as_tensor(f)
    assert f.all() or not f.any(), "mixed stereo / temporal batch"
    return bool(f.all())


def assert_dataset_mode(dataset, name, stereo):
    """Raises ValueError unless every leaf dataset of `dataset` is stereo (stereo=True) or temporal (stereo=False).

    Used by launch_twinst3r.py on every train / test dataset, before the first iteration: a run mixing both modes
    would mix metric and normalized supervision.
    """
    flags = {bool(getattr(d, 'is_stereo', False)) for d in iter_leaf_datasets(dataset)}
    if flags != {stereo}:
        mode = 'stereo' if stereo else 'temporal'
        raise ValueError(f'{name}: --twinst3r_mode {mode} accepts only {mode} datasets '
                         '(the stereo datasets are the Stereo*DUSt3R classes)')

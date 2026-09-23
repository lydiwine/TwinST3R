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
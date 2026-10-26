#!/usr/bin/env python
"""Instantiates the temporal Sintel test set exactly as train_temporal.sh does and loads one batch (run from the repo root)."""
import sys

sys.path.insert(0, '.')
import dust3r.training as training  # noqa: E402

# 8 samples, batch of 2, no worker processes: only checks that the paths and the loader work
ds = ("8 @ SintelDUSt3R(dset='final', z_far=80, S=2, strides=[1,2,3,4,5,6,7,8,9], "
      "resolution=[(512, 224)], seed=777)")
loader = training.build_dataset(ds, 2, 0, test=True)
# same as training.test_one_epoch: ResizedDataset needs set_epoch() before it can be indexed
if hasattr(loader.dataset, 'set_epoch'):
    loader.dataset.set_epoch(0)
if hasattr(loader, 'sampler') and hasattr(loader.sampler, 'set_epoch'):
    loader.sampler.set_epoch(0)
v1, v2 = next(iter(loader))
print('dataset length:', len(loader.dataset))
print('view 1 tensors:', {k: tuple(x.shape) for k, x in v1.items() if hasattr(x, 'shape')})
print('is_stereo flag:', v1.get('is_stereo'), '(None = temporal dataset)')
print('OK')
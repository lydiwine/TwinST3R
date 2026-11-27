"""
Temporal (classic MonST3R) loader for Dynamic Replica, reading data/dr_v2/valid.
(temporal/temporal_dr.py; registered by launch_temporal.py and by tests/smoke_100it.py)

Why this file exists: dust3r/datasets/dynamic_replica.py (DynamicReplicaDUSt3R) hard-codes
`<dataset_location>/frame_annotations_train.json`, but this machine only has
data/dr_v2/valid/frame_annotations_valid.jgz. dust3r/ must not be modified, so this subclass only replaces the
annotation / clip-listing part of __init__. `_get_views` (intrinsics NDC->pixels, pose convention, depth reading,
crop/resize/aug) and `_resample_clips` are inherited unchanged, so a temporal sample is built exactly as in the
stock loader.

Clips are built from the LEFT camera only (consecutive frames of one sequence, same S / strides / clip_step logic
as the stock loader).
"""
import os.path as osp
import sys
from collections import defaultdict

import numpy as np

sys.path.append('.')
from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
from dust3r.datasets.dynamic_replica import DynamicReplicaDUSt3R
from stereo.datasets.stereo_dynamic_replica import _load_annotations, _side_of


class DynamicReplicaTemporalValid(DynamicReplicaDUSt3R):
    def __init__(self,
                 dataset_location='data/dr_v2',
                 dset='valid',
                 use_augs=False,
                 S=2,
                 strides=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                 clip_step=2,
                 quick=False,
                 verbose=False,
                 dist_type=None,
                 clip_step_last_skip=0,
                 *args,
                 **kwargs):
        print('loading Dynamic Replica dataset (temporal, left camera, %s)...' % dset)
        # skip DynamicReplicaDUSt3R.__init__ (hard-coded annotation file) and run the base initialisation
        BaseStereoViewDataset.__init__(self, *args, **kwargs)
        self.dataset_label = 'dynamic_replica'   # stock loader uses 'pointodyssey'; only used as a tag here
        self.split = dset
        self.S = S
        self.verbose = verbose
        self.use_augs = use_augs
        self.strides = strides

        annos, anno_path = _load_annotations(dataset_location, dset)
        print('annotations:', anno_path, '(%d entries)' % len(annos))

        # left camera only, grouped by sequence and sorted by frame number
        by_seq = defaultdict(list)
        for a in annos:
            if _side_of(a) == 'left':
                by_seq[a['sequence_name']].append(a)
        for s in by_seq:
            by_seq[s].sort(key=lambda a: a['frame_number'])

        # base folder to which the annotation paths are relative
        sample = next(iter(by_seq.values()))[0]
        self.base = None
        for base in (osp.join(dataset_location, dset), dataset_location):
            if osp.exists(osp.join(base, sample['image']['path'])):
                self.base = base
                break
        if self.base is None:
            raise FileNotFoundError('image not found: %s' % sample['image']['path'])

        self.sequences = sorted(by_seq.keys())
        if quick:
            self.sequences = self.sequences[:1]
        print('found %d unique videos in %s (dset=%s)' % (len(self.sequences), dataset_location, dset))

        self.rgb_paths, self.depth_paths, self.annotation_paths = [], [], []
        self.full_idxs, self.sample_stride = [], []
        for seq in self.sequences:
            anno = by_seq[seq]
            for stride in strides:
                for ii in range(0, len(anno) - self.S * max(stride, clip_step_last_skip) + 1, clip_step):
                    full_idx = ii + np.arange(self.S) * stride
                    rgb = [osp.join(self.base, anno[i]['image']['path']) for i in full_idx]
                    dep = [osp.join(self.base, anno[i]['depth']['path']) for i in full_idx]
                    if not all(osp.exists(p) for p in rgb + dep):
                        continue
                    self.rgb_paths.append(rgb)
                    self.depth_paths.append(dep)
                    self.annotation_paths.append([anno[i]['viewpoint'] for i in full_idx])
                    self.full_idxs.append(full_idx)
                    self.sample_stride.append(stride)

        self.stride_counts = {s: 0 for s in strides}
        self.stride_idxs = {s: [] for s in strides}
        for i, stride in enumerate(self.sample_stride):
            self.stride_counts[stride] += 1
            self.stride_idxs[stride].append(i)
        print('stride counts:', self.stride_counts)

        if len(strides) > 1 and dist_type is not None:
            self._resample_clips(strides, dist_type)

        print('collected %d clips of length %d in %s (dset=%s)' % (
            len(self.rgb_paths), self.S, dataset_location, dset))

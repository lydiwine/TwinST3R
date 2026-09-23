"""
Dynamic Replica in stereo mode: one sample = a (left, right) pair at the same frame_number.
A sequence (sequence_name, e.g. 'e0ff8f-3_obj') contains both cameras, distinguished by camera_name
(or by the path '<seq>_source_left/...'), each with its own annotations.

To be placed in stereo/datasets/stereo_dynamic_replica.py
Quick test, from the repo root:
    python -m stereo.datasets.stereo_dynamic_replica
"""
import sys
sys.path.append('.')
import os
import os.path as osp
import gzip
import json
from collections import defaultdict
import numpy as np
import torch

# Functions from the existing temporal loader (NDC -> pixels conversion, 16-bit depth reading)
from dust3r.datasets.dynamic_replica import convert_ndc_to_pixel_intrinsics, load_16big_png_depth
from dust3r.utils.image import imread_cv2
from stereo.datasets.stereo_base import StereoPairDataset

torch.multiprocessing.set_sharing_strategy('file_system')

SIDES = ('left', 'right')


def _side_of(a):
    """'left' / 'right': camera_name from the annotation, otherwise inferred from the image path."""
    name = a.get('camera_name') or (a.get('meta') or {}).get('camera_name')
    if name in SIDES:
        return name
    p = a['image']['path']
    for s in SIDES:
        if f'_{s}/' in p:
            return s
    return None


def _load_annotations(dataset_location, dset):
    """Looks for frame_annotations_<dset>.jgz (gzip) or .json in <loc>/<dset>/ then <loc>/."""
    for d in (osp.join(dataset_location, dset), dataset_location):
        for name, opener in ((f'frame_annotations_{dset}.jgz', gzip.open),
                             (f'frame_annotations_{dset}.json', open)):
            p = osp.join(d, name)
            if osp.exists(p):
                with opener(p, 'rt') as f:
                    return json.load(f), p
    raise FileNotFoundError(f'frame_annotations_{dset}.(jgz|json) not found in {dataset_location}')


class StereoDynamicReplicaDUSt3R(StereoPairDataset):
    def __init__(self,
                 dataset_location='data/dr_v2',
                 dset='valid',
                 frame_step=1,             # 1 = every frame; 2 = every other frame, etc.
                 seq_list=None,            # sequence_name to keep (e.g. 'e0ff8f-3_obj')
                 remove_seq_list=None,     # sequence_name to exclude
                 pose_convention='pytorch3d',  # 'monst3r' (= temporal loader) or 'pytorch3d' (with axis flip)
                 quick=False,
                 verbose=False,
                 *args,
                 **kwargs):

        print('loading Dynamic Replica dataset (stereo)...')
        super().__init__(*args, **kwargs)
        self.dataset_label = 'dynamic_replica'
        self.split = dset
        self.verbose = verbose
        self.pose_convention = pose_convention
        assert pose_convention in ('monst3r', 'pytorch3d'), pose_convention
        remove_seq_list = remove_seq_list or []

        # --- annotations, indexed by (sequence_name, frame_number, side) ---
        annos, anno_path = _load_annotations(dataset_location, dset)
        print('annotations:', anno_path, '(%d entries)' % len(annos))
        by_key = {}
        for a in annos:
            side = _side_of(a)
            if side is not None:
                by_key[(a['sequence_name'], a['frame_number'], side)] = a
        if not by_key:
            raise RuntimeError('no left/right annotations found (camera_name / image path)')

        # --- base folder to which annotation paths are relative ---
        sample = next(iter(by_key.values()))
        for base in (osp.join(dataset_location, dset), dataset_location):
            if osp.exists(osp.join(base, sample['image']['path'])):
                self.base = base
                break
        else:
            raise FileNotFoundError('image not found: %s (tried bases: %s/%s and %s)' % (
                sample['image']['path'], dataset_location, dset, dataset_location))

        # --- sequences, sorted left frames ---
        frames_by_seq = defaultdict(list)
        for (seq, fn, side) in by_key:
            if side == 'left':
                frames_by_seq[seq].append(fn)
        seqs = [s for s in sorted(frames_by_seq)
                if s not in remove_seq_list and (seq_list is None or s in seq_list)]
        if quick:
            seqs = seqs[:1]
        print('found %d stereo sequences in %s (dset=%s)' % (len(seqs), dataset_location, dset))

        # --- pairs (left annotation, right annotation) ---
        self.pairs = []
        for seq in seqs:
            n_before = len(self.pairs)
            for fn in sorted(frames_by_seq[seq])[::frame_step]:
                a_l, a_r = by_key[(seq, fn, 'left')], by_key.get((seq, fn, 'right'))
                if a_r is None:
                    continue
                files = [osp.join(self.base, a[k]['path']) for a in (a_l, a_r) for k in ('image', 'depth')]
                if not all(osp.exists(p) for p in files):
                    continue
                self.pairs.append((a_l, a_r))
            if self.verbose:
                print('seq', seq, '->', len(self.pairs) - n_before, 'pairs')

        print('collected %d stereo pairs in %s (dset=%s)' % (len(self.pairs), dataset_location, dset))

    def __len__(self):
        return len(self.pairs)

    def _c2w(self, vp):
        R = np.array(vp['R'], dtype=np.float64)
        T = np.array(vp['T'], dtype=np.float64)
        if self.pose_convention == 'monst3r':
            # identical to the temporal loader
            c2w = np.eye(4)
            c2w[:3, :3] = R.T
            c2w[:3, 3] = -R.T @ T
            return c2w
        # 'pytorch3d': x_cam = R^T X_world + T, X/Y axes flipped relative to OpenCV
        F = np.diag([-1.0, -1.0, 1.0])
        w2c = np.eye(4)
        w2c[:3, :3] = F @ R.T
        w2c[:3, 3] = F @ T
        return np.linalg.inv(w2c)

    def _load_pair(self, idx):
        a_left, a_right = self.pairs[idx]
        out = dict(label=a_left['sequence_name'],
                   instance='%04d' % a_left['frame_number'])
        for side, a in zip(SIDES, (a_left, a_right)):
            img = imread_cv2(osp.join(self.base, a['image']['path']))
            depth = load_16big_png_depth(osp.join(self.base, a['depth']['path']))
            depth[~np.isfinite(depth) | (depth <= 0)] = -1  # invalid = -1 (like stereo Spring / TartanAir)

            vp = a['viewpoint']
            K = convert_ndc_to_pixel_intrinsics(
                vp['focal_length'], vp['principal_point'], img.shape[1], img.shape[0],
                intrinsics_format=vp['intrinsics_format']).astype(np.float32)

            out[side] = dict(img=img, depthmap=depth, K=K, cam2world=self._c2w(vp).astype(np.float32))
        return out


if __name__ == "__main__":
    dataset = StereoDynamicReplicaDUSt3R(
        dataset_location='data/dr_v2',
        dset='valid',
        frame_step=10,
        quick=True,
        resolution=(512, 288),
        aug_crop=16,
        z_far=80)

    print('pairs:', len(dataset))
    for idx in np.linspace(0, len(dataset) - 1, 5).astype(int):
        views = dataset[idx]
        assert len(views) == 2
        for side, v in zip(SIDES, views):
            print(idx, side, tuple(v['img'].shape), 'is_stereo =', v.get('is_stereo'),
                  '| valid = %.2f' % v['valid_mask'].mean(), '|', v['label'], v['instance'])

        # Pose convention diagnostic: the right camera should be offset by +b on x
        # from the left camera, with no relative rotation (R ≈ I, t ≈ (+b, 0, 0)).
        rel = np.linalg.inv(views[0]['camera_pose']) @ views[1]['camera_pose']
        print('   relative pose left->right: t =', np.round(rel[:3, 3], 4),
              '| max|R-I| = %.4f' % np.abs(rel[:3, :3] - np.eye(3)).max())
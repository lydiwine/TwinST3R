"""
TartanAir in stereo mode: one sample = a (left, right) pair at the same timestamp.

To be placed in stereo/datasets/stereo_tartanair.py
Quick test, from the repo root:
    python -m stereo.datasets.stereo_tartanair
"""
import sys
sys.path.append('.')
import os
import os.path as osp
import glob
import numpy as np
import torch

# Functions from the existing temporal loader (same pose and depth convention)
from dust3r.datasets.tartanair import depth_read, xyzqxqyqxqw_to_c2w
from dust3r.utils.image import imread_cv2
from stereo.datasets.stereo_base import StereoPairDataset

torch.multiprocessing.set_sharing_strategy('file_system')

TARTANAIR_BASELINE = 0.25  # meters
# Fixed intrinsics (640x480), identical for left/right
TARTANAIR_K = np.array([[320.0, 0.0, 320.0],
                        [0.0, 320.0, 240.0],
                        [0.0, 0.0, 1.0]], dtype=np.float32)

SIDES = ('left', 'right')


def _list_ids(directory, suffix):
    """Frame ids present in `directory` (e.g. 000012_left.png with suffix='_left.png' -> 12)."""
    if not osp.isdir(directory):
        return set()
    return {int(f[:-len(suffix)]) for f in os.listdir(directory) if f.endswith(suffix)}


class StereoTartanAirDUSt3R(StereoPairDataset):
    def __init__(self,
                 dataset_location='data/TartanAir',
                 dset='Hard',           # 'Easy' or 'Hard'
                 frame_step=1,          # 1 = every frame; 2 = every other frame, etc.
                 seq_list=None,         # 'env-P###' labels to keep (e.g. for a val split)
                 remove_seq_list=None,  # 'env-P###' labels to exclude
                 quick=False,
                 verbose=False,
                 *args,
                 **kwargs):

        print('loading TartanAir dataset (stereo)...')
        super().__init__(*args, **kwargs)
        self.dataset_label = 'tartanair'
        self.split = dset
        self.verbose = verbose
        remove_seq_list = remove_seq_list or []

        # --- sequences: ROOT/<env>/<dset>/P###/ ---
        seq_dirs = sorted(glob.glob(osp.join(dataset_location, '*/', dset, '*/')))
        self.sequences = []
        for s in seq_dirs:
            label = self._seq_label(s)
            if label in remove_seq_list:
                continue
            if seq_list is not None and label not in seq_list:
                continue
            self.sequences.append(s)
        if quick:
            self.sequences = self.sequences[:1]
        print('found %d sequences in %s (dset=%s)' % (len(self.sequences), dataset_location, dset))

        # --- list of pairs (sequence, frame_id) ---
        self._poses = {}   # seq -> pose_left.txt (one line per frame, ids starting at 0)
        self.pairs = []
        for seq in self.sequences:
            poses = np.loadtxt(osp.join(seq, 'pose_left.txt'))
            self._poses[seq] = poses

            # a frame is kept only if both image AND depth exist on both sides
            ids = (_list_ids(osp.join(seq, 'image_left'), '_left.png')
                   & _list_ids(osp.join(seq, 'image_right'), '_right.png')
                   & _list_ids(osp.join(seq, 'depth_left'), '_left_depth.npy')
                   & _list_ids(osp.join(seq, 'depth_right'), '_right_depth.npy'))
            ids = sorted(i for i in ids if 0 <= i < len(poses))
            ids = ids[::frame_step]
            if not ids:
                print('WARNING: no valid pair in', seq)
                continue
            self.pairs.extend((seq, i) for i in ids)
            if self.verbose:
                print('seq', seq, '->', len(ids), 'pairs')

        print('collected %d stereo pairs in %s (dset=%s)' % (len(self.pairs), dataset_location, dset))

    @staticmethod
    def _seq_label(seq):
        """'.../<env>/<dset>/P000/' -> '<env>-P000' (same label as the temporal loader)."""
        parts = osp.normpath(seq).split(os.sep)
        return parts[-3] + '-' + parts[-1]

    def __len__(self):
        return len(self.pairs)

    def _load_pair(self, idx):
        seq, fid = self.pairs[idx]

        # Pose: pose_left.txt = LEFT camera only (NED -> cam2world conversion from the temporal loader).
        # Right camera = left shifted by +B along the left camera's x axis
        # (after conversion, camera x = right).
        c2w_left = np.asarray(xyzqxqyqxqw_to_c2w(self._poses[seq][fid]), dtype=np.float64)
        T = np.eye(4)
        T[0, 3] = TARTANAIR_BASELINE
        c2w_right = c2w_left @ T

        out = dict(label=self._seq_label(seq), instance='%06d' % fid)
        for side, c2w in zip(SIDES, (c2w_left, c2w_right)):
            img = imread_cv2(osp.join(seq, f'image_{side}', f'{fid:06d}_{side}.png'))
            depth = depth_read(osp.join(seq, f'depth_{side}', f'{fid:06d}_{side}_depth.npy')).astype(np.float32)
            depth[~np.isfinite(depth) | (depth <= 0)] = -1  # invalid = -1 (like stereo Spring)

            out[side] = dict(img=img, depthmap=depth, K=TARTANAIR_K.copy(), cam2world=c2w.astype(np.float32))
        return out


if __name__ == "__main__":
    dataset = StereoTartanAirDUSt3R(
        dataset_location='data/TartanAir',
        dset='Hard',
        frame_step=2,
        quick=True,
        resolution=(512, 384),
        aug_crop=16)

    print('pairs:', len(dataset))
    for idx in np.linspace(0, len(dataset) - 1, 5).astype(int):
        views = dataset[idx]
        assert len(views) == 2
        for side, v in zip(SIDES, views):
            print(idx, side, tuple(v['img'].shape), 'is_stereo =', v.get('is_stereo'),
                  '| valid = %.2f' % v['valid_mask'].mean(), '|', v['label'], v['instance'])

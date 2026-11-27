"""
Spring in stereo mode: one sample = one (left, right) pair at the same timestamp.

To be placed in stereo/datasets/stereo_spring.py
Quick test, from the repo root:
    python -m stereo.datasets.stereo_spring
"""
import sys
sys.path.append('.')
import os
import os.path as osp
import glob
import numpy as np
import torch

# Read / conversion functions from the existing temporal loader (same depth convention)
from dust3r.datasets.spring_dataset import readDsp5Disp, get_depth, SPRING_BASELINE
from dust3r.utils.image import imread_cv2
from stereo.datasets.stereo_base import StereoPairDataset

torch.multiprocessing.set_sharing_strategy('file_system')

SIDES = ('left', 'right')


def _list_ids(directory, prefix, ext):
    """Frame ids present in `directory` (e.g. frame_left_0001.png -> 1)."""
    if not osp.isdir(directory):
        return set()
    return {int(f[len(prefix) + 1:-len(ext)]) for f in os.listdir(directory)
            if f.startswith(prefix + '_') and f.endswith(ext)}


class StereoSpringDUSt3R(StereoPairDataset):
    def __init__(self,
                 dataset_location='data/spring',
                 dset='',
                 frame_step=1,          # 1 = every frame; 2 = every other frame, etc.
                 seq_list=None,         # if given: keep only these sequences (e.g. for a val split)
                 remove_seq_list=None,  # sequences to exclude
                 quick=False,
                 verbose=False,
                 *args,
                 **kwargs):

        print('loading Spring dataset (stereo)...')
        super().__init__(*args, **kwargs)
        self.dataset_label = 'Spring'
        self.split = dset
        self.verbose = verbose
        remove_seq_list = remove_seq_list or []

        # --- sequences ---
        seq_dirs = sorted(glob.glob(osp.join(dataset_location, dset, '*/')))
        seq_dirs = [s for s in seq_dirs
                    if osp.basename(osp.normpath(s)) not in remove_seq_list
                    and (seq_list is None or osp.basename(osp.normpath(s)) in seq_list)]
        if quick:
            seq_dirs = seq_dirs[:1]
        self.sequences = seq_dirs
        print('found %d sequences in %s (dset=%s)' % (len(self.sequences), dataset_location, dset))

        # --- list of pairs (sequence, frame_id) ---
        self._cams = {}   # seq -> (extrinsics, intrinsics)
        self.pairs = []
        for seq in self.sequences:
            extrinsics = np.loadtxt(osp.join(seq, 'cam_data/extrinsics.txt'))
            intrinsics = np.loadtxt(osp.join(seq, 'cam_data/intrinsics.txt'))
            self._cams[seq] = (extrinsics, intrinsics)

            # a frame is kept only if both image AND disparity exist on both sides
            ids = (_list_ids(osp.join(seq, 'frame_left'), 'frame_left', '.png')
                   & _list_ids(osp.join(seq, 'frame_right'), 'frame_right', '.png')
                   & _list_ids(osp.join(seq, 'disp1_left'), 'disp1_left', '.dsp5')
                   & _list_ids(osp.join(seq, 'disp1_right'), 'disp1_right', '.dsp5'))
            # Spring ids start at 1; annotation row = id - 1
            ids = sorted(i for i in ids if 1 <= i <= min(len(extrinsics), len(intrinsics)))
            ids = ids[::frame_step]
            if not ids:
                print('WARNING: no valid pair in', seq)
                continue
            self.pairs.extend((seq, i) for i in ids)
            if self.verbose:
                print('seq', seq, '->', len(ids), 'pairs')

        print('collected %d stereo pairs in %s (dset=%s)' % (len(self.pairs), dataset_location, dset))

    def __len__(self):
        return len(self.pairs)

    def _load_pair(self, idx):
        seq, fid = self.pairs[idx]
        extrinsics, intrinsics = self._cams[seq]
        extr, intr = extrinsics[fid - 1], intrinsics[fid - 1]

        # Intrinsics: identical left/right (rectified cameras)
        K = np.eye(3, dtype=np.float32)
        K[0, 0], K[1, 1], K[0, 2], K[1, 2] = intr[0], intr[1], intr[2], intr[3]

        # Poses: extrinsics.txt = world->cam for the LEFT camera only.
        # Right camera = left shifted by +B along the left camera's x axis.
        c2w_left = np.linalg.inv(np.reshape(extr, (4, 4)).astype(np.float64))
        T = np.eye(4)
        T[0, 3] = SPRING_BASELINE
        c2w_right = c2w_left @ T

        out = dict(label=osp.basename(osp.normpath(seq)), instance='%04d' % fid)
        for side, c2w in zip(SIDES, (c2w_left, c2w_right)):
            img = imread_cv2(osp.join(seq, f'frame_{side}', f'frame_{side}_{fid:04d}.png'))

            # Reference camera disparity -> metric depth (same as the temporal loader)
            
            disp = readDsp5Disp(osp.join(seq, f'disp1_{side}', f'disp1_{side}_{fid:04d}.dsp5'))
            with np.errstate(divide='ignore', invalid='ignore'):
            # disp is in UHD units (2x grid) whereas intr (fx) is calibrated in HD:
            # disp is brought back to HD units before get_depth so that fx/disp is consistent
                depth = get_depth(disp / 2.0, intr).astype(np.float32)
            depth = np.ascontiguousarray(depth[::2, ::2])   # GT is 2x larger than the image
            depth[~np.isfinite(depth) | (depth <= 0)] = -1  # invalid = -1 (temporal loader convention)

            out[side] = dict(img=img, depthmap=depth, K=K.copy(), cam2world=c2w.astype(np.float32))
        return out


if __name__ == "__main__":
    dataset = StereoSpringDUSt3R(
        dataset_location='data/spring',
        dset='',
        frame_step=2,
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
                  '| valid = %.2f' % v['valid_mask'].mean(), '|', v['instance'])

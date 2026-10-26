"""
KITTI Stereo 2015 in stereo mode: one sample = one (left, right) pair, frame 10.

    class : StereoKittiDUSt3R
    label : 'kitti_stereo'
    data  : /datasets/kitti_stereo_2015/training

Files used:
    image_2/<id>_<img_frame>.png      left image
    image_3/<id>_<img_frame>.png      right image
    disp_occ_0/<id>_10.png            left-view disparity, uint16 / 256, 0 = invalid (sparse LiDAR GT)
                                      (disp_noc_0 if `disp_type='noc'`)
    calib_cam_to_cam/<id>.txt         P_rect_02 (left) and P_rect_03 (right) projection matrices

Derived here (KITTI provides neither poses nor depth):
    - K          : P_rect_02[:3, :3] (checked equal to P_rect_03[:3, :3])
    - baseline B : (P_rect_02[0,3] - P_rect_03[0,3]) / fx   (metres)
    - depth left : Z = fx * B / disp
    - depth right: left depth forward-warped with d = fx * B / Z (z-buffer, holes = -1)
    - poses      : left = identity (no ego-motion, a single pair), right = left shifted by +B along x
                   (same convention as Spring and Sintel stereo)

To be placed in stereo/datasets/stereo_kitti.py
Quick test, from the repo root:
    python -m stereo.datasets.stereo_kitti
"""
import sys
sys.path.append('.')
import os
import os.path as osp
import cv2
import numpy as np
import torch

from dust3r.utils.image import imread_cv2
from stereo.datasets.stereo_base import StereoPairDataset
# Same helper as for Sintel (could be moved to stereo/utils.py)
from stereo.datasets.stereo_sintel import depth_left_to_right

torch.multiprocessing.set_sharing_strategy('file_system')

SIDES = ('left', 'right')
IMG_DIR = {'left': 'image_2', 'right': 'image_3'}


def read_kitti_disparity(path):
    """uint16 PNG -> float32 disparity in pixels, 0 = invalid."""
    d = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert d is not None and d.dtype == np.uint16, f'unexpected disparity file: {path}'
    return d.astype(np.float32) / 256.0


def read_kitti_calib(path):
    """Parse calib_cam_to_cam: returns {'P_rect_02': 3x4, 'P_rect_03': 3x4} (float64)."""
    out = {}
    with open(path) as f:
        for line in f:
            if ':' not in line:
                continue
            key, val = line.split(':', 1)
            if key in ('P_rect_02', 'P_rect_03'):
                out[key] = np.array(val.split(), dtype=np.float64).reshape(3, 4)
    assert len(out) == 2, f'P_rect_02 / P_rect_03 not found in {path}'
    return out


class StereoKittiDUSt3R(StereoPairDataset):
    def __init__(self,
                 dataset_location='/datasets/kitti_stereo_2015/training',
                 dset='',               # kept for CLI compatibility with the other loaders (unused)
                 disp_type='occ',       # 'occ' (all GT pixels) or 'noc' (non-occluded only)
                 img_frame='10',        # image suffix: <id>_<img_frame>.png (to check on disk)
                 frame_step=1,          # 1 = every pair; 2 = every other pair, etc.
                 seq_list=None,         # if given: keep only these ids (e.g. ['000000', '000001'])
                 remove_seq_list=None,  # ids to exclude
                 baseline=None,         # None = per-pair baseline from the calibration; else a fixed value in metres (e.g. 0.54)
                 quick=False,
                 verbose=False,
                 *args,
                 **kwargs):

        print('loading KITTI 2015 dataset (stereo)...')
        super().__init__(*args, **kwargs)
        self.dataset_label = 'kitti_stereo'
        self.split = disp_type
        self.root = dataset_location
        self.disp_type = disp_type
        self.img_frame = img_frame
        self.verbose = verbose
        self.fixed_baseline = None if baseline is None else float(baseline)
        remove_seq_list = remove_seq_list or []

        disp_dir = osp.join(dataset_location, f'disp_{disp_type}_0')
        assert osp.isdir(disp_dir), f'missing {disp_dir}'

        # --- list of pairs: ids having left + right image, disparity and calibration ---
        ids = sorted(f[:-len('_10.png')] for f in os.listdir(disp_dir) if f.endswith('_10.png'))
        ids = [i for i in ids
               if i not in remove_seq_list and (seq_list is None or i in seq_list)
               and osp.isfile(self._img(i, 'left')) and osp.isfile(self._img(i, 'right'))
               and osp.isfile(self._calib_path(i))]
        ids = ids[::frame_step]
        if quick:
            ids = ids[:1]
        if not ids:
            print('WARNING: no valid pair found. Check img_frame (images are looked up as '
                  f'{IMG_DIR["left"]}/<id>_{img_frame}.png) and the folder names in {dataset_location}')
        self.pairs = ids

        # --- calibration (small: parsed once) ---
        self._calib = {}
        baselines = []
        for i in self.pairs:
            c = read_kitti_calib(self._calib_path(i))
            P2, P3 = c['P_rect_02'], c['P_rect_03']
            fx = P2[0, 0]
            # rectified pair: same K on both sides, only P[0,3] differs
            if not np.allclose(P2[:3, :3], P3[:3, :3], atol=1e-3):
                print(f'WARNING {i}: K_left != K_right in calib (max diff = '
                      f'{np.abs(P2[:3, :3] - P3[:3, :3]).max():.4f})')
            B = (P2[0, 3] - P3[0, 3]) / fx   # baseline from the calibration (metres)
            baselines.append(B)
            if self.fixed_baseline is not None:
                B = self.fixed_baseline      # same fixed baseline for every pair (depth AND right-camera pose)
            self._calib[i] = (P2[:3, :3].astype(np.float32), float(B))
        if baselines:
            b = np.array(baselines)
            print('collected %d stereo pairs in %s (disp=%s) | baseline: median %.4f, min %.4f, max %.4f'
                  % (len(self.pairs), dataset_location, disp_type, np.median(b), b.min(), b.max()))
            if (b.max() - b.min()) / np.median(b) > 0.01:
                print('WARNING: baseline varies by more than 1% across pairs')
            if self.fixed_baseline is not None:
                print('using a fixed baseline of %.4f m for all pairs (calibration median %.4f m)'
                      % (self.fixed_baseline, np.median(b)))

    # ------------------------------------------------------------------ paths
    def _img(self, i, side):
        return osp.join(self.root, IMG_DIR[side], f'{i}_{self.img_frame}.png')

    def _calib_path(self, i):
        return osp.join(self.root, 'calib_cam_to_cam', f'{i}.txt')

    def __len__(self):
        return len(self.pairs)

    # ------------------------------------------------------------------- load
    def _load_pair(self, idx):
        i = self.pairs[idx]
        K, B = self._calib[i]

        # Poses: no ego-motion for a single pair. Left = identity, right = +B along x.
        c2w_left = np.eye(4)
        T = np.eye(4)
        T[0, 3] = B
        c2w_right = c2w_left @ T

        # Left depth from the sparse LiDAR disparity (0 = invalid -> -1)
        disp = read_kitti_disparity(osp.join(self.root, f'disp_{self.disp_type}_0', f'{i}_10.png'))
        depth_l = np.full(disp.shape, -1, dtype=np.float32)
        m = disp > 0
        depth_l[m] = (float(K[0, 0]) * B / disp[m]).astype(np.float32)
        depth_r = depth_left_to_right(depth_l, float(K[0, 0]), B)

        out = dict(label='kitti_2015', instance=i)
        for side, c2w, depth in zip(SIDES, (c2w_left, c2w_right), (depth_l, depth_r)):
            img = imread_cv2(self._img(i, side))
            assert img.shape[:2] == depth.shape, f'image/GT size mismatch for {i}: {img.shape} vs {depth.shape}'
            out[side] = dict(img=img, depthmap=depth, K=K.copy(), cam2world=c2w.astype(np.float32))
        return out


def _check_geometry(ds, idx):
    """Photometric check of baseline sign and magnitude: the right image sampled at x - d
    must match the left image better than at x + d or x (on the pixels having a GT)."""
    p = ds._load_pair(idx)
    L, R = p['left'], p['right']
    fx = float(L['K'][0, 0])
    B = ds._calib[p['instance']][1]
    z = L['depthmap']
    H, W = z.shape
    ys, xs = np.nonzero(z > 0)
    d = fx * B / z[ys, xs]
    gl = L['img'].astype(np.float32).mean(-1)
    gr = R['img'].astype(np.float32).mean(-1)
    res = {}
    for name, sgn in (('x-d', -1), ('x+d', 1), ('x', 0)):
        xr = np.rint(xs + sgn * d).astype(np.int64)
        ok = (xr >= 0) & (xr < W)
        res[name] = np.abs(gl[ys[ok], xs[ok]] - gr[ys[ok], xr[ok]]).mean()
    print('geometry check %s | B = %.4f | mean |I_L - I_R| at x-d: %.2f | x+d: %.2f | x: %.2f'
          % (p['instance'], B, res['x-d'], res['x+d'], res['x']),
          '-> OK' if res['x-d'] < min(res['x+d'], res['x']) else '-> PROBLEM')
    print('   GT valid (left): %.2f | (right, warped): %.2f'
          % ((z > 0).mean(), (R['depthmap'] > 0).mean()))


if __name__ == "__main__":
    dataset = StereoKittiDUSt3R(
        dataset_location='/datasets/kitti_stereo_2015/training',
        disp_type='occ',
        frame_step=10,
        resolution=(512, 288),
        aug_crop=16,
        z_far=80)

    print('pairs:', len(dataset))
    for idx in np.linspace(0, len(dataset) - 1, 5).astype(int):
        _check_geometry(dataset, idx)
        views = dataset[idx]
        assert len(views) == 2
        for side, v in zip(SIDES, views):
            print(idx, side, tuple(v['img'].shape), 'is_stereo =', v.get('is_stereo'),
                  '| valid = %.2f' % v['valid_mask'].mean(), '|', v['instance'])
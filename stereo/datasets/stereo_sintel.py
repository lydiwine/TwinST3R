"""
Sintel in stereo mode: one sample = one (left, right) pair at the same frame.

Distinct from dust3r/datasets/sintel.py (SintelDUSt3R: temporal clips, label 'sintel'):
    class : StereoSintelDUSt3R
    label : 'sintel_stereo'
    data  : data/sintel_stereo/training

Files used (MPI-Sintel stereo training set), with dset = 'clean' | 'final':
    {dset}_left/<seq>/frame_XXXX.png, {dset}_right/<seq>/frame_XXXX.png
    depth/<seq>/frame_XXXX.dpt          left-view depth
    camdata_left/<seq>/frame_XXXX.cam   left intrinsics + extrinsics (world->cam)
    disparities/<seq>/frame_XXXX.png    left-view disparity, only used to MEASURE the baseline

There is no right camera file and no right depth map. They are derived here:
    - baseline B   : measured on the data, B = median(disp * depth / fx)  (or given explicitly)
    - right pose   : left pose shifted by +B along the left camera x axis (same convention as Spring)
    - right depth  : left depth forward-warped with d = fx * B / Z (z-buffer, holes = -1)

To be placed in stereo/datasets/stereo_sintel.py
Quick test, from the repo root:
    python -m stereo.datasets.stereo_sintel
"""
import sys
sys.path.append('.')
import os
import os.path as osp
import glob
import numpy as np
import PIL.Image
import torch

# Read functions from the existing temporal loader (nothing is modified there)
from dust3r.datasets.sintel import depth_read, cam_read
from dust3r.utils.image import imread_cv2
from stereo.datasets.stereo_base import StereoPairDataset

torch.multiprocessing.set_sharing_strategy('file_system')

SIDES = ('left', 'right')


def disparity_read(filename):
    """Sintel disparity encoding (same as sdk/python/sintel_io.py)."""
    f = np.array(PIL.Image.open(filename))
    r, g, b = (f[..., i].astype(np.float64) for i in range(3))
    return r * 4 + g / 2 ** 6 + b / 2 ** 14


def _list_ids(directory, ext):
    """Frame ids present in `directory` (frame_0001.png -> 1)."""
    if not osp.isdir(directory):
        return set()
    return {int(f[len('frame_'):-len(ext)]) for f in os.listdir(directory)
            if f.startswith('frame_') and f.endswith(ext)}


def depth_left_to_right(depth_l, fx, baseline):
    """Forward-warp the left depth map into the right view (rectified pair).
    Pixel (y, x) of the left view lands on (y, x - fx*B/Z) in the right view.
    The nearest surface wins (z-buffer). Pixels nobody lands on are -1."""
    H, W = depth_l.shape
    ys, xs = np.nonzero(depth_l > 0)
    z = depth_l[ys, xs]
    xr = np.rint(xs - fx * baseline / z).astype(np.int64)
    ok = (xr >= 0) & (xr < W)
    out = np.full((H, W), np.inf, dtype=np.float32)
    np.minimum.at(out, (ys[ok], xr[ok]), z[ok])
    out[~np.isfinite(out)] = -1
    return out


class StereoSintelDUSt3R(StereoPairDataset):
    def __init__(self,
                 dataset_location='data/sintel_stereo/training',
                 dset='clean',          # 'clean' or 'final'
                 frame_step=1,          # 1 = every frame; 2 = every other frame, etc.
                 seq_list=None,         # if given: keep only these sequences
                 remove_seq_list=None,  # sequences to exclude
                 baseline=0.01,         # None = measured on the data; else 0.01 m
                 quick=False,
                 verbose=False,
                 *args,
                 **kwargs):

        print('loading Sintel dataset (stereo)...')
        super().__init__(*args, **kwargs)
        self.dataset_label = 'sintel_stereo'   # the temporal Sintel loader uses 'sintel'
        self.split = dset
        self.root = dataset_location
        self.dset = dset
        self.verbose = verbose
        remove_seq_list = remove_seq_list or []

        # --- sequences ---
        names = sorted(osp.basename(osp.normpath(s))
                       for s in glob.glob(osp.join(dataset_location, f'{dset}_left', '*/')))
        names = [n for n in names
                 if n not in remove_seq_list and (seq_list is None or n in seq_list)]
        if quick:
            names = names[:1]
        self.sequences = names
        print('found %d sequences in %s (dset=%s)' % (len(self.sequences), dataset_location, dset))

        # --- list of pairs (sequence, frame_id) ---
        self.pairs = []
        for seq in self.sequences:
            # a frame is kept only if every needed file exists
            ids = (_list_ids(self._p(f'{dset}_left', seq), '.png')
                   & _list_ids(self._p(f'{dset}_right', seq), '.png')
                   & _list_ids(self._p('depth', seq), '.dpt')
                   & _list_ids(self._p('camdata_left', seq), '.cam')
                   & _list_ids(self._p('disparities', seq), '.png'))
            ids = sorted(ids)[::frame_step]
            if not ids:
                print('WARNING: no valid pair in', seq)
                continue
            self.pairs.extend((seq, i) for i in ids)
            if self.verbose:
                print('seq', seq, '->', len(ids), 'pairs')

        # --- baseline ---
        self.baseline = float(baseline) if baseline is not None else self._estimate_baseline()
        print('collected %d stereo pairs in %s (dset=%s) | baseline = %.6f'
              % (len(self.pairs), dataset_location, dset, self.baseline))

    # ------------------------------------------------------------------ paths
    def _p(self, folder, seq, fid=None, ext=None):
        d = osp.join(self.root, folder, seq)
        return d if fid is None else osp.join(d, f'frame_{fid:04d}{ext}')

    # --------------------------------------------------------------- baseline
    def _estimate_baseline(self):
        """B = fx * ... inverted: disp = fx * B / Z  ->  B = disp * Z / fx.
        Median over valid pixels of the first frame of each sequence, then median over sequences."""
        per_seq = []
        for seq in self.sequences:
            fids = [f for s, f in self.pairs if s == seq]
            if not fids:
                continue
            fid = fids[0]
            depth = depth_read(self._p('depth', seq, fid, '.dpt'))
            disp = disparity_read(self._p('disparities', seq, fid, '.png'))
            K, _ = cam_read(self._p('camdata_left', seq, fid, '.cam'))
            m = (disp > 1) & np.isfinite(depth) & (depth > 0)
            if m.sum() == 0:
                continue
            per_seq.append(float(np.median(disp[m] * depth[m] / K[0, 0])))
            if self.verbose:
                print('baseline %s = %.6f' % (seq, per_seq[-1]))
        assert per_seq, 'cannot estimate the baseline: no valid pixel found'
        B = float(np.median(per_seq))
        spread = (max(per_seq) - min(per_seq)) / B
        if spread > 0.01:
            print('WARNING: baseline varies by %.1f%% across sequences (min %.6f, max %.6f)'
                  % (100 * spread, min(per_seq), max(per_seq)))
        return B

    def __len__(self):
        return len(self.pairs)

    # ------------------------------------------------------------------- load
    def _load_pair(self, idx):
        seq, fid = self.pairs[idx]

        # Intrinsics: identical left/right (rectified cameras). Extrinsics: world->cam, left only.
        M, N = cam_read(self._p('camdata_left', seq, fid, '.cam'))
        K = np.asarray(M, dtype=np.float32)
        R, t = np.asarray(N[:3, :3], dtype=np.float64), np.asarray(N[:3, 3], dtype=np.float64)
        c2w_left = np.eye(4)
        c2w_left[:3, :3] = R.T
        c2w_left[:3, 3] = -R.T @ t
        # Right camera = left shifted by +B along the left camera x axis
        T = np.eye(4)
        T[0, 3] = self.baseline
        c2w_right = c2w_left @ T

        depth_l = depth_read(self._p('depth', seq, fid, '.dpt')).astype(np.float32)
        depth_l[~np.isfinite(depth_l) | (depth_l <= 0)] = -1   # invalid = -1 (loader convention)
        depth_r = depth_left_to_right(depth_l, float(K[0, 0]), self.baseline)

        out = dict(label=seq, instance='%04d' % fid)
        for side, c2w, depth in zip(SIDES, (c2w_left, c2w_right), (depth_l, depth_r)):
            img = imread_cv2(self._p(f'{self.dset}_{side}', seq, fid, '.png'))
            out[side] = dict(img=img, depthmap=depth, K=K.copy(), cam2world=c2w.astype(np.float32))
        return out


def _check_geometry(ds, idx):
    """Photometric sanity check of the stereo geometry (baseline sign and magnitude).
    The right image sampled at x - d must match the left image better than at x + d or x."""
    p = ds._load_pair(idx)
    L, R = p['left'], p['right']
    fx = float(L['K'][0, 0])
    z = L['depthmap']
    H, W = z.shape
    ys, xs = np.nonzero(z > 0)
    d = fx * ds.baseline / z[ys, xs]
    gl = L['img'].astype(np.float32).mean(-1)
    gr = R['img'].astype(np.float32).mean(-1)
    res = {}
    for name, sgn in (('x-d', -1), ('x+d', 1), ('x', 0)):
        xr = np.rint(xs + sgn * d).astype(np.int64)
        ok = (xr >= 0) & (xr < W)
        res[name] = np.abs(gl[ys[ok], xs[ok]] - gr[ys[ok], xr[ok]]).mean()
    print('geometry check %s %s | mean |I_L - I_R| at x-d: %.2f | x+d: %.2f | x: %.2f'
          % (p['label'], p['instance'], res['x-d'], res['x+d'], res['x']),
          '-> OK' if res['x-d'] < min(res['x+d'], res['x']) else '-> PROBLEM')
    print('   right depth valid: %.2f | left depth valid: %.2f'
          % ((R['depthmap'] > 0).mean(), (z > 0).mean()))


if __name__ == "__main__":
    dataset = StereoSintelDUSt3R(
        dataset_location='data/sintel_stereo/training',
        dset='clean',
        frame_step=10,
        quick=False,
        verbose=True,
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

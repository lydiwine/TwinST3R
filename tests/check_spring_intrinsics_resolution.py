# stereo/tests/check_spring_intrinsics_resolution.py
"""
Resolve the remaining ambiguity in the Spring depth-conversion pipeline:
does intrinsics.txt correspond to the RGB (HD, 1x) resolution, or to the
disparity ground-truth (super-resolved UHD, 2x) resolution?

Method: compare the principal point (cx, cy) stored in intrinsics.txt against
half the width/height of (a) the raw RGB image and (b) the raw .dsp5
disparity map, read directly from disk with no cropping/resizing applied.
A well-calibrated principal point should sit close to the image center of
whichever resolution the intrinsics were computed for -- this settles the
question empirically instead of relying on external documentation, which
does not specify this detail explicitly.

This does NOT touch any dust3r/ source file: it reads the same raw files
that stereo_spring.py reads, independently, purely for inspection.
"""
import os.path as osp
import glob
import numpy as np
import h5py
from PIL import Image

DATASET_LOCATION = 'data/spring'
N_SAMPLES = 10  # small number: this is a static calibration check, not a per-sample stat


def read_disp_shape(path):
    """Read only the shape of the disparity map, without loading pixel data
    into a numpy copy beyond what h5py needs."""
    with h5py.File(path, 'r') as f:
        return f['disparity'].shape  # (H, W)


def main():
    seq_dirs = sorted(glob.glob(osp.join(DATASET_LOCATION, '*/')))
    assert seq_dirs, f'no sequences found under {DATASET_LOCATION}'
    seq = seq_dirs[0]  # a single sequence is enough: intrinsics format is a per-dataset convention

    intrinsics = np.loadtxt(osp.join(seq, 'cam_data', 'intrinsics.txt'))
    print(f'sequence: {seq}')
    print(f'intrinsics.txt: {intrinsics.shape[0]} rows (one per frame)\n')

    # sample a few frame ids that actually have both image and disparity on disk
    left_imgs = sorted(glob.glob(osp.join(seq, 'frame_left', 'frame_left_*.png')))
    ids = []
    for p in left_imgs:
        fid = int(osp.basename(p)[len('frame_left_'):-len('.png')])
        disp_path = osp.join(seq, 'disp1_left', f'disp1_left_{fid:04d}.dsp5')
        if osp.exists(disp_path):
            ids.append(fid)
        if len(ids) >= N_SAMPLES:
            break
    assert ids, 'no frame with both image and disparity found'

    print(f"{'fid':>5s} {'img (WxH)':>12s} {'disp (WxH)':>12s} {'ratio':>7s} "
          f"{'cx':>8s} {'cy':>8s} {'img_w/2':>9s} {'img_h/2':>9s} "
          f"{'disp_w/2':>9s} {'disp_h/2':>9s}")

    ratios = []
    for fid in ids:
        img_path = osp.join(seq, 'frame_left', f'frame_left_{fid:04d}.png')
        disp_path = osp.join(seq, 'disp1_left', f'disp1_left_{fid:04d}.dsp5')

        img_w, img_h = Image.open(img_path).size  # PIL gives (W, H)
        disp_h, disp_w = read_disp_shape(disp_path)  # h5py/numpy convention is (H, W)

        ratio_w = disp_w / img_w
        ratio_h = disp_h / img_h
        ratios.append((ratio_w, ratio_h))

        row = intrinsics[fid - 1]
        cx, cy = row[2], row[3]  # same column layout as stereo_spring.py: intr[0]=fx, [1]=fy, [2]=cx, [3]=cy

        print(f'{fid:5d} {f"{img_w}x{img_h}":>12s} {f"{disp_w}x{disp_h}":>12s} '
              f'{ratio_w:6.2f}x {cx:8.2f} {cy:8.2f} {img_w/2:9.2f} {img_h/2:9.2f} '
              f'{disp_w/2:9.2f} {disp_h/2:9.2f}')

    ratios = np.array(ratios)
    print(f'\ndisp/img resolution ratio: mean_w={ratios[:,0].mean():.3f}  mean_h={ratios[:,1].mean():.3f}')
    print('(expected ~2.0 if the GT is indeed super-resolved UHD relative to HD RGB, per the Spring paper)')


if __name__ == '__main__':
    main()
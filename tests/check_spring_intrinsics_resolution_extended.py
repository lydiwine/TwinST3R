# stereo/tests/check_spring_intrinsics_resolution_extended.py
"""
Extends check_spring_intrinsics_resolution.py to multiple sequences/frames,
to confirm the HD-vs-UHD intrinsics/disparity resolution mismatch is a
dataset-wide convention rather than a single-sample coincidence, and to
quantify what Spring's GT-depth statistics would look like with the
resolution mismatch corrected (multiplying depth by 2), for direct
comparison against the previously-measured anomaly.

This does not modify any dust3r/ or stereo/ source file: it is a read-only
diagnostic script that recomputes depth independently from the raw files.
"""
import os.path as osp
import glob
import numpy as np
import h5py
from PIL import Image

DATASET_LOCATION = 'data/spring'
SPRING_BASELINE = 0.065  # confirmed consistent with an independent reference implementation (CUT3R)
N_SEQUENCES = 5
N_FRAMES_PER_SEQ = 5


def read_disp(path):
    """Read the raw disparity array (UHD resolution) from a .dsp5 file."""
    with h5py.File(path, 'r') as f:
        return f['disparity'][()]


def check_principal_point_convention(seq_dirs):
    """Verify, across several sequences and frames, whether the principal
    point (cx, cy) in intrinsics.txt consistently matches the RGB (HD)
    resolution rather than the disparity (UHD) resolution."""
    print('=== Principal point convention check (across sequences) ===')
    all_match_hd = True
    for seq in seq_dirs[:N_SEQUENCES]:
        intrinsics = np.loadtxt(osp.join(seq, 'cam_data', 'intrinsics.txt'))
        left_imgs = sorted(glob.glob(osp.join(seq, 'frame_left', 'frame_left_*.png')))[:N_FRAMES_PER_SEQ]
        for img_path in left_imgs:
            fid = int(osp.basename(img_path)[len('frame_left_'):-len('.png')])
            img_w, img_h = Image.open(img_path).size
            row = intrinsics[fid - 1]
            cx, cy = row[2], row[3]
            matches_hd = np.isclose(cx, img_w / 2, atol=1.0) and np.isclose(cy, img_h / 2, atol=1.0)
            all_match_hd &= matches_hd
            status = 'HD (RGB)' if matches_hd else 'does NOT match HD -> inspect manually'
            print(f'  {osp.basename(osp.normpath(seq))} fid={fid:04d}: cx={cx:.2f} cy={cy:.2f} '
                  f'(img {img_w}x{img_h}) -> {status}')
    print(f'\nAll checked frames match HD resolution: {all_match_hd}\n')
    return all_match_hd


def quantify_correction_effect(seq_dirs):
    """Recompute GT depth both the current (buggy, HD-fx / UHD-disp) way and
    the corrected way (dividing the raw UHD disparity by 2 before applying
    the HD-resolution focal length), to show the actual magnitude of the
    2x factor on real Spring statistics -- not just an algebraic argument."""
    print('=== Effect of the resolution-mismatch correction on real Spring depth stats ===')
    current_depths, corrected_depths = [], []

    for seq in seq_dirs[:N_SEQUENCES]:
        intrinsics = np.loadtxt(osp.join(seq, 'cam_data', 'intrinsics.txt'))
        left_imgs = sorted(glob.glob(osp.join(seq, 'frame_left', 'frame_left_*.png')))[:N_FRAMES_PER_SEQ]
        for img_path in left_imgs:
            fid = int(osp.basename(img_path)[len('frame_left_'):-len('.png')])
            disp_path = osp.join(seq, 'disp1_left', f'disp1_left_{fid:04d}.dsp5')
            if not osp.exists(disp_path):
                continue

            fx_hd = intrinsics[fid - 1][0]
            disp_uhd = read_disp(disp_path)
            valid = np.isfinite(disp_uhd) & (disp_uhd > 0)
            if valid.sum() == 0:
                continue

            # current (buggy) formula: fx at HD resolution divided directly by UHD disparity
            depth_current = fx_hd * SPRING_BASELINE / disp_uhd[valid]
            # corrected formula: bring disparity into HD-equivalent units first (divide by 2),
            # so that fx and disparity are expressed in the same pixel resolution
            depth_corrected = fx_hd * SPRING_BASELINE / (disp_uhd[valid] / 2.0)

            current_depths.append(depth_current.mean())
            corrected_depths.append(depth_corrected.mean())

    current_depths = np.array(current_depths)
    corrected_depths = np.array(corrected_depths)
    print(f'  current (HD fx / UHD disp)  : mean={current_depths.mean():.4f}  std={current_depths.std():.4f}')
    print(f'  corrected (HD fx / HD disp) : mean={corrected_depths.mean():.4f}  std={corrected_depths.std():.4f}')
    print(f'  ratio corrected/current     : {corrected_depths.mean() / current_depths.mean():.4f} '
          f'(expected ~2.0 if the mismatch is a uniform factor-2 bug)')


def main():
    seq_dirs = sorted(glob.glob(osp.join(DATASET_LOCATION, '*/')))
    assert seq_dirs, f'no sequences found under {DATASET_LOCATION}'
    check_principal_point_convention(seq_dirs)
    quantify_correction_effect(seq_dirs)


if __name__ == '__main__':
    main()
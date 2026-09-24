# stereo/tests/check_sky_mask_excludes_clipped_depth.py
"""
Quick check: does compute_sky_mask (stereo/sky_mask.py) already exclude the
float16-max-clipped depth pixels observed in TartanAir (depth == 65504,
the IEEE754 half-precision max, likely a clipping artifact from the
simulator's depth export)?

Two things are checked independently, since sky_mask and valid_mask are
separate fields in the view contract (stereo_base.py / base_stereo_view_dataset.py):
  - valid_mask: computed from depthmap>0 and finiteness only. 65504 is finite
    and positive, so it is NOT expected to be excluded by valid_mask alone.
  - sky_mask: unknown internal logic (never inspected in this conversation),
    tested here purely empirically against the clipped pixels.

Near-max, not exact-equality, is used as the detection threshold: after
_crop_resize_if_necessary (Lanczos downscale + bilinear crop), interpolation
can slightly blur the exact 65504 value at the boundary of clipped regions.
"""
import numpy as np
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R

N_SAMPLES = 50
CLIP_VALUE = 65504.0          # IEEE754 float16 max
NEAR_CLIP_THRESHOLD = 60000.0  # tolerance band below the exact clip value, to absorb resize interpolation


def main():
    dataset = StereoTartanAirDUSt3R(
        dataset_location='data/TartanAir', dset='Hard', frame_step=1,
        quick=False, resolution=(512, 384), aug_crop=16,
    )
    total = len(dataset)
    n = min(N_SAMPLES, total)
    rng = np.random.default_rng(0)
    indices = rng.choice(total, size=n, replace=False)

    total_pixels = 0
    clipped_pixels = 0
    clipped_and_sky_masked = 0
    clipped_and_valid = 0

    for idx in indices:
        views = dataset[int(idx)]
        for view in views:
            depth = np.asarray(view['depthmap'])
            near_clip = depth >= NEAR_CLIP_THRESHOLD

            total_pixels += depth.size
            clipped_pixels += near_clip.sum()

            if 'sky_mask' in view:
                sky = np.asarray(view['sky_mask']).astype(bool)
                clipped_and_sky_masked += (near_clip & sky).sum()
            else:
                # flagged rather than assumed: if this ever prints, sky_mask
                # is not being attached the way stereo_base.py's __getitem__ suggests
                print(f'WARNING: view has no sky_mask key (idx={idx})')

            valid = np.asarray(view['valid_mask']).astype(bool)
            clipped_and_valid += (near_clip & valid).sum()

    if clipped_pixels == 0:
        print(f'No pixels >= {NEAR_CLIP_THRESHOLD} found in {n} sampled pairs. '
              f'Either the clipping is rarer than the earlier percentile table suggested, '
              f'or these particular samples did not hit it — consider raising N_SAMPLES.')
        return

    frac_sky = clipped_and_sky_masked / clipped_pixels
    frac_valid = clipped_and_valid / clipped_pixels

    print(f'sampled pairs: {n} / {total} total')
    print(f'total pixels examined: {total_pixels}')
    print(f'pixels with depth >= {NEAR_CLIP_THRESHOLD} ("near-clip"): {clipped_pixels} '
          f'({100 * clipped_pixels / total_pixels:.3f}% of all pixels)')
    print(f'fraction of near-clip pixels excluded by sky_mask: {frac_sky:.4f}')
    print(f'fraction of near-clip pixels still marked valid (valid_mask=True): {frac_valid:.4f}')

    if frac_sky > 0.95:
        print('-> sky_mask already excludes the clipped-depth pixels almost entirely: safe as-is.')
    elif frac_valid > 0.05:
        print('-> WARNING: a non-negligible fraction of clipped-depth pixels are still '
              'marked valid AND not excluded by sky_mask. These would reach StereoRegr3D '
              'as metric targets at ~65504m, which is not a physically meaningful depth.')
    else:
        print('-> ambiguous result: neither clearly safe nor clearly problematic, inspect '
              'compute_sky_mask source directly before concluding.')


if __name__ == '__main__':
    main()
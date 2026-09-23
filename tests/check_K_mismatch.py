# tests/check_K_mismatch.py
"""Checks whether fy/cy differ between K_L and K_R on a few stereo pairs.
Distinguishes two sub-cases:
  (a) fy_R/fy_L ≈ 1 but cy_R - cy_L != 0 -> dv constant independent of v
  (b) fy_R/fy_L != 1                       -> dv linear in v
Run: python -m tests.check_K_mismatch
"""
import numpy as np


def check_K_mismatch(view_L, view_R, tag=""):
    KL = np.asarray(view_L['camera_intrinsics'], dtype=np.float64)
    KR = np.asarray(view_R['camera_intrinsics'], dtype=np.float64)
    fy_L, fy_R = KL[1, 1], KR[1, 1]
    cy_L, cy_R = KL[1, 2], KR[1, 2]
    dv_const = cy_R - cy_L                          # constant term of the formula
    slope = (fy_R / fy_L - 1.0)                     # slope in (v - cy_L)
    print(f"  {tag} fy_L={fy_L:8.4f} fy_R={fy_R:8.4f} "
          f"ratio={fy_R/fy_L:.6f} | cy_L={cy_L:7.3f} cy_R={cy_R:7.3f} "
          f"Δcy={cy_R-cy_L:+.4f}px | slope={(fy_R/fy_L-1)*100:+.4f}%")
    return dict(fy_L=fy_L, fy_R=fy_R, cy_L=cy_L, cy_R=cy_R,
                ratio=fy_R / fy_L, dcy=cy_R - cy_L, slope=slope)


def build_datasets():
    from stereo.datasets.stereo_spring import StereoSpringDUSt3R
    from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
    from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
    return {
        'Spring': StereoSpringDUSt3R(
            dataset_location='data/spring', dset='', frame_step=2,
            resolution=(512, 288), aug_crop=16, z_far=80),
        'TartanAir': StereoTartanAirDUSt3R(
            dataset_location='data/TartanAir', dset='Hard', frame_step=2,
            resolution=(512, 384), aug_crop=16),
        'DynamicReplica': StereoDynamicReplicaDUSt3R(
            dataset_location='data/dr_v2', dset='valid', frame_step=10,
            resolution=(512, 288), aug_crop=16, z_far=80),
    }


# indices already logged with high dv (see test_reprojection)
IDX_BY_
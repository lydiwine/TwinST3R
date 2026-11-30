"""
Closed-loop reprojection test for the stereo training datasets.

Checks that depthmap + camera_pose + K are consistent between the left and the right view:
left pixel -> 3D (left depth) -> right camera -> right pixel -> 3D (right depth) -> left camera -> left pixel.
Pass criteria (median over the sampled pairs):
    cycle error < 2 px, |z_projected / z_right - 1| <= 0.1, |dv| <= 1 px (rectified pair: horizontal epipolar lines).
"""
import numpy as np
import pytest

from conftest import STEREO_TRAINING_DATASETS, build_stereo_training_dataset

N_PAIRS = 10
SEED = 0


# ---------- geometry helpers (numpy only) ----------

def _get_depth_pose_K(view):
    """Returns (depth HxW, cam2world 4x4, K 3x3) as float32."""
    K = np.asarray(view['camera_intrinsics'], dtype=np.float32)
    c2w = np.asarray(view['camera_pose'], dtype=np.float32)
    d = np.asarray(view['depthmap'], dtype=np.float32)
    assert d.ndim == 2, f'unexpected depthmap shape: {d.shape}'
    return d, c2w, K


def _backproject(uv, depth, K):
    """uv (N,2), depth (N,), K 3x3 -> points (N,3) in the camera frame."""
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * depth
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], axis=-1)


def _project(P, K):
    """P (N,3) in the camera frame -> (uv (N,2), z (N,))."""
    z = P[:, 2]
    z_safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = K[0, 0] * P[:, 0] / z_safe + K[0, 2]
    v = K[1, 1] * P[:, 1] / z_safe + K[1, 2]
    return np.stack([u, v], axis=-1), z


def _sample_nearest(depth, uv):
    """Nearest-neighbour sampling of depth (H,W) at pixels uv (N,2)."""
    H, W = depth.shape
    u = np.clip(np.round(uv[:, 0]).astype(np.int64), 0, W - 1)
    v = np.clip(np.round(uv[:, 1]).astype(np.int64), 0, H - 1)
    return depth[v, u]


def reproject_pair(view_L, view_R):
    """Per-pair statistics, or None if no pixel is valid in both views."""
    dL, c2wL, KL = _get_depth_pose_K(view_L)
    dR, c2wR, KR = _get_depth_pose_K(view_R)
    assert dR.shape == dL.shape, f'different depthmap sizes: {dL.shape} vs {dR.shape}'

    # valid: finite positive depth in both views, 2-pixel border ignored
    valid = np.isfinite(dL) & (dL > 0) & np.isfinite(dR) & (dR > 0)
    m = 2
    valid[:m, :] = valid[-m:, :] = False
    valid[:, :m] = valid[:, -m:] = False
    if not valid.any():
        return None

    vs, us = np.nonzero(valid)
    uv_L = np.stack([us, vs], axis=-1).astype(np.float32)
    dL_valid = dL[vs, us]

    # left pixel -> 3D in the left camera -> right camera -> right pixel
    T_LR = np.linalg.inv(c2wR) @ c2wL          # P_R = T_LR @ P_L
    P_R = _backproject(uv_L, dL_valid, KL) @ T_LR[:3, :3].T + T_LR[:3, 3]
    uv_R, z_R = _project(P_R, KR)

    dR_s = _sample_nearest(dR, uv_R)
    ok = np.isfinite(dR_s) & (dR_s > 0)
    if not ok.any():
        return None
    uv_L, uv_R, z_R, dR_s = uv_L[ok], uv_R[ok], z_R[ok], dR_s[ok]

    # back from the right view, with the right depth, to the left pixel
    T_RL = np.linalg.inv(T_LR)
    P_L2 = _backproject(uv_R, dR_s, KR) @ T_RL[:3, :3].T + T_RL[:3, 3]
    uv_L2, _ = _project(P_L2, KL)

    return dict(
        cycle_median=float(np.median(np.linalg.norm(uv_L2 - uv_L, axis=-1))),
        dv_median=float(np.median(np.abs(uv_R[:, 1] - uv_L[:, 1]))),
        ratio_z_median=float(np.median(z_R / np.maximum(dR_s, 1e-6))),
    )


@pytest.mark.data
@pytest.mark.parametrize('name', STEREO_TRAINING_DATASETS)
def test_closed_loop_reprojection(name):
    ds = build_stereo_training_dataset(name)
    rng = np.random.default_rng(SEED)
    idxs = np.sort(rng.choice(len(ds), size=min(N_PAIRS, len(ds)), replace=False))

    stats = []
    for i in idxs:
        view_L, view_R = ds[int(i)][:2]
        s = reproject_pair(view_L, view_R)
        if s is not None:
            stats.append(s)
    assert stats, f'{name}: no valid pixel in any sampled pair'

    cycle = np.median([s['cycle_median'] for s in stats])
    ratio = np.median([s['ratio_z_median'] for s in stats])
    dv = np.median([s['dv_median'] for s in stats])
    assert cycle < 2, f'{name}: median cycle error {cycle:.3f} px >= 2 px'
    assert abs(ratio - 1) <= 0.1, f'{name}: z ratio {ratio:.3f} (about 2 or 0.5 means a GT scale factor error)'
    assert dv <= 1, f'{name}: |dv| {dv:.3f} px > 1 px (pair not rectified, or wrong pose)'

import numpy as np
from scipy import ndimage


# Per-dataset config.
#   enabled=False -> compute_sky_mask always returns an empty mask (no sky).
#   depth_thresh : depth beyond which a pixel is a sky candidate, chosen per dataset from its depth percentiles.
#   keep_only_top_connected : keep only the connected component touching the top.
#   min_size : minimum size (pixels) to keep a component.
SKY_CONFIG = {
    'Spring':          dict(enabled=True,  depth_thresh=720.0,  keep_only_top_connected=True,  min_size=500),
    'tartanair':       dict(enabled=True,  depth_thresh=150.0, keep_only_top_connected=True,  min_size=500),
    'dynamic_replica': dict(enabled=False, depth_thresh=None,  keep_only_top_connected=False, min_size=500),  # indoor
    'sintel_stereo':   dict(enabled=True, depth_thresh=350.0, keep_only_top_connected=True, min_size=500),
    'kitti_stereo':    dict(enabled=False, depth_thresh=None,  keep_only_top_connected=False, min_size=500),  # LiDAR ground truth
}


def compute_sky_mask(depthmap, dataset_label):
    """depthmap : HxW float32 (metric depth, -1 or NaN = invalid).
    Returns a bool HxW, True = sky."""
    cfg = SKY_CONFIG.get(dataset_label)
    if cfg is None:
        raise ValueError(f"unknown dataset for sky_mask: {dataset_label!r}")

    d = np.asarray(depthmap, dtype=np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    H, W = d.shape

    # dataset without sky (e.g. indoor): empty mask, no processing
    if not cfg['enabled']:
        return np.zeros((H, W), dtype=bool)

    valid = np.isfinite(d) & (d > 0)
    cand = valid & (d > cfg['depth_thresh'])
    if not cand.any():
        return np.zeros((H, W), dtype=bool)

    lbl, n = ndimage.label(cand, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return np.zeros((H, W), dtype=bool)

    keep = np.zeros(n + 1, dtype=bool)
    if cfg['keep_only_top_connected']:
        top_labels = np.unique(lbl[0, :])
        for l in top_labels:
            if l != 0:
                keep[l] = True
    else:
        keep[1:] = True

    sizes = ndimage.sum(np.ones_like(lbl), lbl, index=np.arange(1, n + 1))
    for i, s in enumerate(sizes, start=1):
        if s < cfg['min_size']:
            keep[i] = False

    return keep[lbl].astype(bool)

import torch
import torch
import torch.nn.functional as F


def compute_disparity_from_depth(depth1, baseline, fx, eps=1e-6):
    """
    depth1  : (B,H,W) GT metric depth (corrected), camera1 frame
    baseline: (B,)    cam1->cam2 translation along x, camera1 frame (expected > 0)
    fx      : (B,)    camera1 x focal length (final K, post crop/resize)
    Returns disp (B,H,W) in pixels: d(p) such that p-d(p) points to the pixel
    corresponding in image 2 (rectified stereo, cf. formula depth=baseline*fx/disp).
    """
    return baseline[:, None, None] * fx[:, None, None] / depth1.clamp(min=eps)


def warp_to_reference(x2, disp):
    """
    x2  : (B,H,W,C) tensor in image 2 (pointmap or confidence, C arbitrary)
    disp: (B,H,W)   horizontal disparity d(p) in pixels
    Samples x2 at position (u - d(p), v) via bilinear interpolation.
    Returns (warped (B,H,W,C), in_bounds (B,H,W) bool).
    """
    B, H, W, C = x2.shape
    device = x2.device
    ys, xs = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    xs = xs.unsqueeze(0).expand(B, -1, -1).float()
    ys = ys.unsqueeze(0).expand(B, -1, -1).float()

    xs_src = xs - disp  # p - d(p)
    grid_x = 2.0 * xs_src / max(W - 1, 1) - 1.0
    grid_y = 2.0 * ys / max(H - 1, 1) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (B,H,W,2)

    warped = F.grid_sample(x2.permute(0, 3, 1, 2), grid, mode='bilinear',
                            padding_mode='zeros', align_corners=True)
    warped = warped.permute(0, 2, 3, 1)  # (B,H,W,C)

    in_bounds = (xs_src >= 0) & (xs_src <= W - 1)
    return warped, in_bounds


def iter_leaf_datasets(ds):
    if hasattr(ds, 'datasets'):
        for d in ds.datasets:
            yield from iter_leaf_datasets(d)
    elif hasattr(ds, 'dataset'):
        yield from iter_leaf_datasets(ds.dataset)
    else:
        yield ds

def dataset_mode(ds, name):
    flags = {getattr(d, 'is_stereo', False) for d in iter_leaf_datasets(ds)}
    assert len(flags) == 1, f"{name}: mélange stéréo/temporel interdit ({flags})"
    return flags.pop()

def batch_is_stereo(views):
    f = views[0].get('is_stereo', None)
    if f is None:
        return False
    f = torch.as_tensor(f)
    assert f.all() or not f.any(), "batch mixte"
    return bool(f.all())


def assert_stereo_only(dataset, name):
    """Raises ValueError unless every leaf dataset of `dataset` is a stereo dataset (is_stereo = True).

    Used by launch_stereo.py on every train / test dataset, before the first iteration: a stereo run
    that also received a temporal dataset would mix metric and normalized supervision.
    """
    flags = {getattr(d, 'is_stereo', False) for d in iter_leaf_datasets(dataset)}
    if flags != {True}:
        raise ValueError(f'{name}: launch_stereo.py only accepts stereo datasets (Stereo*DUSt3R classes); '
                         'use launch_temporal.py for temporal runs')

# --------------------------------------------------------
# Stereo-specific losses: metric supervision for stereo batches,
# untouched dust3r behavior for temporal batches.
# dust3r/losses.py and dust3r/utils/geometry.py are NEVER modified.
# --------------------------------------------------------
import torch
from dust3r.inference import get_pred_pts3d
from dust3r.utils.geometry import inv, geotrf
from dust3r.inference import get_pred_pts3d
from dust3r.utils.geometry import inv, geotrf
from stereo.utils import batch_is_stereo, compute_disparity_from_depth, warp_to_reference
from dust3r.losses import Regr3D, Regr3D_ShiftInv, Regr3D_ScaleInv, Regr3D_ScaleShiftInv, MultiLoss



class StereoMetricMixin:
    """
    Mixin to be combined (multiple inheritance, PLACED BEFORE the dust3r class)
    with any class from the Regr3D family:
        class StereoX(StereoMetricMixin, Regr3D_ScaleInv): pass

    is_stereo == False: 100% delegation to super().get_all_pts3d(**kw) ->
        bit-identical result to the wrapped dust3r class, whatever it is
        (norm_mode, shift-inv, scale-inv...).

    is_stereo == True: returns the RAW (metric) GT and pred pointmaps,
        expressed in view 1's frame, exactly as Regr3D does BEFORE
        any call to normalize_pointcloud(). The normalization factor is
        forced to 1. Since super() is never called on this path, any
        additional logic from Regr3D_ShiftInv / ScaleInv / ScaleShiftInv
        is also short-circuited (not just the base norm_mode).
    """

    def get_all_pts3d(self, gt1, gt2, pred1, pred2, **kw):
        if not batch_is_stereo([gt1]):
            return super().get_all_pts3d(gt1, gt2, pred1, pred2, **kw)

        dist_clip = kw.get('dist_clip', None)

        # same convention as Regr3D: everything is expressed relative to view 1's camera
        in_camera1 = inv(gt1['camera_pose'])
        gt_pts1 = geotrf(in_camera1, gt1['pts3d'])
        gt_pts2 = geotrf(in_camera1, gt2['pts3d'])

        valid1 = gt1['valid_mask'].clone()
        valid2 = gt2['valid_mask'].clone()
        
        # --- M_sky(p): excludes the sky from metric supervision ---
        sky1 = gt1.get('sky_mask')
        sky2 = gt2.get('sky_mask')
        if sky1 is not None:
            valid1 &= ~sky1.bool()
        if sky2 is not None:
            valid2 &= ~sky2.bool()

        if dist_clip is not None:
            dis1 = gt_pts1.norm(dim=-1)
            dis2 = gt_pts2.norm(dim=-1)
            valid1 = valid1 & (dis1 <= dist_clip)
            valid2 = valid2 & (dis2 <= dist_clip)

        pr_pts1 = get_pred_pts3d(gt1, pred1, use_pose=False)
        pr_pts2 = get_pred_pts3d(gt2, pred2, use_pose=True)

        # metric scale: no normalization, factor forced to 1
        norm_factor = gt_pts1.new_ones(gt_pts1.shape[0])

        # monitoring values must be python floats: MetricLogger.update() calls .item() on tensors,
        # which fails for a (B,) tensor with B > 1
        monitoring = {'norm_factor': float(norm_factor.mean())}

        return gt_pts1, gt_pts2, pr_pts1, pr_pts2, valid1, valid2, monitoring


def L_cross_consistency(gt1, gt2, pred1, pred2, use_sky_mask=True, eps=1e-6, reduction='mean'):
    """
    L_cross_consistency = sum_p M_valid(p) . w(p) . ||X1_pred(p) - X2_pred(p - d(p))||

    - X1_pred / X2_pred : network predictions, already in the common frame
      (same convention as StereoMetricMixin: use_pose=False for the reference
      view, use_pose=True for the other view)
    - d(p) : derived from the corrected GT depth and the real baseline
      (never from the raw disparity of a .dsp5 file or similar), to stay
      consistent with the scale used by L_geo_stereo
    - w(p) = C1(p).C2(p-d(p))
    - M_valid(p) = valid GT depth at p & (p-d(p)) inside the image
                   & (optional) sky mask of view 1

    WARNING: assumes that pred1['conf']/pred2['conf'] are the confidence
    keys in the model output dicts -- to be adapted if the name differs.
    """
    X1_pred = get_pred_pts3d(gt1, pred1, use_pose=False)
    X2_pred = get_pred_pts3d(gt2, pred2, use_pose=True)

    conf1 = pred1['conf']
    conf2 = pred2['conf']

    depth1 = geotrf(inv(gt1['camera_pose']), gt1['pts3d'])[..., 2]
    valid_depth1 = gt1['valid_mask']

    rel = inv(gt1['camera_pose']) @ gt2['camera_pose']
    baseline = rel[:, 0, 3]                       # expected > 0 (cam2 to the right of cam1)
    fx = gt1['camera_intrinsics'][:, 0, 0]

    disp = compute_disparity_from_depth(depth1, baseline, fx, eps=eps)

    X2_warped, in_bounds = warp_to_reference(X2_pred, disp)
    conf2_warped, _ = warp_to_reference(conf2.unsqueeze(-1), disp)
    conf2_warped = conf2_warped.squeeze(-1)

    valid = valid_depth1 & in_bounds
    if use_sky_mask:
        sky1 = gt1.get('sky_mask')
        if sky1 is not None:
            valid = valid & (~sky1.bool())

    w = conf1 * conf2_warped
    dist = torch.norm(X1_pred - X2_warped, dim=-1)
    per_pixel = w * dist * valid.float()

    if reduction == 'mean':
        denom = valid.float().sum().clamp(min=1.0)
        return per_pixel.sum() / denom
    return per_pixel.sum()

class CrossConsistencyLoss(MultiLoss):
    """
Consistency between the two PREDICTED pointmaps (never against the GT
    directly). Composable like the rest of the repo:
        StereoRegr3D_ScaleShiftInv(...) + 0.5*CrossConsistencyLoss(...)

    - use_sky_mask : enables/disables sky mask filtering in M_valid (ablation)
    - stereo_only  : if True, loss = 0 for a temporal batch (no known
      correspondence in monocular mode)
   """
    def __init__(self, use_sky_mask=True, stereo_only=True, reduction='mean'):
        super().__init__()
        self.use_sky_mask = use_sky_mask
        self.stereo_only = stereo_only
        self.reduction = reduction
    

    def get_name(self):
        return f'CrossConsistencyLoss(use_sky_mask={self.use_sky_mask})'

    def compute_loss(self, gt1, gt2, pred1, pred2, **kw):
        if self.stereo_only and not batch_is_stereo([gt1]):
            zero = gt1['pts3d'].new_zeros(())
            return zero, {self.get_name(): 0.0}

        loss = L_cross_consistency(gt1, gt2, pred1, pred2,
                                    use_sky_mask=self.use_sky_mask,
                                    reduction=self.reduction)
        return loss, {self.get_name(): float(loss)}

class StereoRegr3D(StereoMetricMixin, Regr3D):
    pass


class StereoRegr3D_ShiftInv(StereoMetricMixin, Regr3D_ShiftInv):
    pass


class StereoRegr3D_ScaleInv(StereoMetricMixin, Regr3D_ScaleInv):
    pass


class StereoRegr3D_ScaleShiftInv(StereoMetricMixin, Regr3D_ScaleShiftInv):
    pass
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
from stereo.utils import batch_is_stereo
from dust3r.losses import Regr3D, Regr3D_ShiftInv, Regr3D_ScaleInv, Regr3D_ScaleShiftInv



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


class StereoRegr3D(StereoMetricMixin, Regr3D):
    pass


class StereoRegr3D_ShiftInv(StereoMetricMixin, Regr3D_ShiftInv):
    pass


class StereoRegr3D_ScaleInv(StereoMetricMixin, Regr3D_ScaleInv):
    pass


class StereoRegr3D_ScaleShiftInv(StereoMetricMixin, Regr3D_ScaleShiftInv):
    pass
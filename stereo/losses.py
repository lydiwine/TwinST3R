# --------------------------------------------------------
# Stereo-specific losses: metric supervision for stereo batches,
# untouched dust3r behavior for temporal batches.
# dust3r/losses.py and dust3r/utils/geometry.py are NEVER modified.
# --------------------------------------------------------
from dust3r.losses import Regr3D, Regr3D_ShiftInv, Regr3D_ScaleInv, Regr3D_ScaleShiftInv
from dust3r.inference import get_pred_pts3d
from dust3r.utils.geometry import inv, geotrf

from stereo.utils import batch_is_stereo


class StereoMetricMixin:
    """
    Mixin à combiner (héritage multiple, PLACÉ AVANT la classe dust3r) avec
    n'importe quelle classe de la famille Regr3D :
        class StereoX(StereoMetricMixin, Regr3D_ScaleInv): pass

    is_stereo == False : délégation à 100% à super().get_all_pts3d(**kw) ->
        résultat bit-identique à la classe dust3r encapsulée, quelle qu'elle
        soit (norm_mode, shift-inv, scale-inv...).

    is_stereo == True : renvoie les pointmaps GT et pred BRUTES (métriques),
        exprimées dans le repère de la vue 1, exactement comme Regr3D AVANT
        tout appel à normalize_pointcloud(). Le facteur de normalisation est
        forcé à 1. Comme super() n'est jamais appelé sur ce chemin, toute
        logique supplémentaire de Regr3D_ShiftInv / ScaleInv / ScaleShiftInv
        est également court-circuitée (pas seulement le norm_mode de base).
    """

    def get_all_pts3d(self, gt1, gt2, pred1, pred2, **kw):
        if not batch_is_stereo([gt1]):
            return super().get_all_pts3d(gt1, gt2, pred1, pred2, **kw)

        dist_clip = kw.get('dist_clip', None)

        # même convention que Regr3D : tout est exprimé par rapport à la caméra de la vue 1
        in_camera1 = inv(gt1['camera_pose'])
        gt_pts1 = geotrf(in_camera1, gt1['pts3d'])
        gt_pts2 = geotrf(in_camera1, gt2['pts3d'])

        valid1 = gt1['valid_mask'].clone()
        valid2 = gt2['valid_mask'].clone()

        if dist_clip is not None:
            dis1 = gt_pts1.norm(dim=-1)
            dis2 = gt_pts2.norm(dim=-1)
            valid1 = valid1 & (dis1 <= dist_clip)
            valid2 = valid2 & (dis2 <= dist_clip)

        pr_pts1 = get_pred_pts3d(gt1, pred1, use_pose=False)
        pr_pts2 = get_pred_pts3d(gt2, pred2, use_pose=True)

        # échelle métrique : aucune normalisation, facteur forcé à 1
        norm_factor = gt_pts1.new_ones(gt_pts1.shape[0])
        monitoring = {'norm_factor': norm_factor}

        return gt_pts1, gt_pts2, pr_pts1, pr_pts2, valid1, valid2, monitoring


class StereoRegr3D(StereoMetricMixin, Regr3D):
    pass


class StereoRegr3D_ShiftInv(StereoMetricMixin, Regr3D_ShiftInv):
    pass


class StereoRegr3D_ScaleInv(StereoMetricMixin, Regr3D_ScaleInv):
    pass


class StereoRegr3D_ScaleShiftInv(StereoMetricMixin, Regr3D_ScaleShiftInv):
    pass

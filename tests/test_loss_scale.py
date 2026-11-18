"""
StereoMetricMixin behaviour: unchanged MonST3R loss on temporal batches, metric (no normalization) on stereo batches.
CPU only, synthetic data.
"""
import torch
from dust3r.losses import Regr3D, L21
from stereo.losses import StereoRegr3D

B, H, W = 2, 16, 16
torch.manual_seed(0)


def make_views(is_stereo, scale_pred=1.0):
    gt_pts1 = torch.randn(B, H, W, 3)
    gt_pts2 = torch.randn(B, H, W, 3)
    valid1 = torch.ones(B, H, W, dtype=torch.bool)
    valid2 = torch.ones(B, H, W, dtype=torch.bool)
    cam = torch.eye(4).unsqueeze(0).repeat(B, 1, 1)
    flag = torch.full((B,), is_stereo, dtype=torch.bool)

    gt1 = {'camera_pose': cam, 'pts3d': gt_pts1, 'valid_mask': valid1, 'is_stereo': flag}
    gt2 = {'camera_pose': cam, 'pts3d': gt_pts2, 'valid_mask': valid2, 'is_stereo': flag}
    pred1 = {'pts3d': scale_pred * gt_pts1.clone()}
    pred2 = {'pts3d_in_other_view': scale_pred * gt_pts2.clone()}
    return gt1, gt2, pred1, pred2


def test_temporal_matches_original_exactly():
    gt1, gt2, pred1, pred2 = make_views(is_stereo=False, scale_pred=1.7)
    old = Regr3D(L21, norm_mode='avg_dis')
    new = StereoRegr3D(L21, norm_mode='avg_dis')
    loss_old, _ = old.compute_loss(gt1, gt2, pred1, pred2)
    loss_new, _ = new.compute_loss(gt1, gt2, pred1, pred2)
    assert torch.allclose(loss_old, loss_new)


def test_temporal_stays_scale_invariant():
    gt1, gt2, pred1, pred2 = make_views(is_stereo=False, scale_pred=2.0)
    new = StereoRegr3D(L21, norm_mode='avg_dis')
    loss, _ = new.compute_loss(gt1, gt2, pred1, pred2)
    assert loss.item() < 1e-4


def test_stereo_pred_equals_gt_gives_zero_loss():
    gt1, gt2, pred1, pred2 = make_views(is_stereo=True, scale_pred=1.0)
    new = StereoRegr3D(L21, norm_mode='avg_dis')
    loss, _ = new.compute_loss(gt1, gt2, pred1, pred2)
    assert loss.item() < 1e-5


def test_stereo_not_scale_invariant():
    gt1, gt2, pred1, pred2 = make_views(is_stereo=True, scale_pred=2.0)
    new = StereoRegr3D(L21, norm_mode='avg_dis')
    loss, _ = new.compute_loss(gt1, gt2, pred1, pred2)
    assert loss.item() > 0.1


def test_stereo_norm_factor_is_one():
    gt1, gt2, pred1, pred2 = make_views(is_stereo=True, scale_pred=2.0)
    new = StereoRegr3D(L21, norm_mode='avg_dis')
    *_, monitoring = new.get_all_pts3d(gt1, gt2, pred1, pred2)
    # monitoring values are python floats (MetricLogger calls .item() on tensors)
    assert monitoring['norm_factor'] == 1.0

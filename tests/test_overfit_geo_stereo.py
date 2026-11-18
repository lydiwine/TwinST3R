"""
Overfitting sanity check for the stereo loss.

A randomly initialized model (all parameters trainable) is trained on 2 stereo pairs of one dataset with
ConfLoss(StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis'), alpha=0.2), the training criterion of the stereo run.
The loss must go down.
"""
import pytest
import torch
from torch.utils.data import default_collate

from conftest import dataset_path, require_cuda

MODEL_STR = ("AsymmetricCroCo3DStereo(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', "
             "img_size=(512, 512), head_type='dpt', output_mode='pts3d', depth_mode=('exp', -inf, inf), "
             "conf_mode=('exp', 1, inf), enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, "
             "dec_embed_dim=768, dec_depth=12, dec_num_heads=12, freeze='encoder')")


def overfit(dataset, criterion, n_pairs=2, n_iters=1500, lr=1e-4, seed=0, device='cuda'):
    """Trains a fresh model on the first `n_pairs` samples; returns (first loss, last loss)."""
    import numpy as np
    from dust3r.model import AsymmetricCroCo3DStereo, inf  # noqa: F401  (used by eval(MODEL_STR))
    from dust3r.utils.device import todevice

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    batch = [tuple(dataset[i]) for i in range(min(n_pairs, len(dataset)))]
    view1, view2 = todevice(default_collate(batch), device)

    model = eval(MODEL_STR).to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    first = None
    for _ in range(n_iters):
        opt.zero_grad()
        pred1, pred2 = model(view1, view2)
        loss, _ = criterion(view1, view2, pred1, pred2)
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()
    return first, loss.item()


def _build(name):
    from stereo.datasets.stereo_spring import StereoSpringDUSt3R
    from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
    from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
    from stereo.datasets.stereo_sintel import StereoSintelDUSt3R
    from stereo.datasets.stereo_kitti import StereoKittiDUSt3R
    if name == 'sintel':
        return StereoSintelDUSt3R(dataset_location=dataset_path('sintel_stereo'), dset='clean', frame_step=2,
                                  resolution=(512, 288), aug_crop=16, z_far=80)
    if name == 'kitti':
        return StereoKittiDUSt3R(dataset_location=dataset_path('kitti_stereo'), dset='', disp_type='occ',
                                 img_frame='10', frame_step=10, resolution=(512, 160), aug_crop=16, z_far=80)
    if name == 'tartanair':
        return StereoTartanAirDUSt3R(dataset_location=dataset_path('tartanair'), dset='Hard', quick=True,
                                     resolution=(512, 288), aug_crop=16, z_far=80)
    if name == 'spring':
        return StereoSpringDUSt3R(dataset_location=dataset_path('spring'), quick=True,
                                  resolution=(512, 288), aug_crop=16, z_far=80)
    if name == 'dynamic_replica':
        return StereoDynamicReplicaDUSt3R(dataset_location=dataset_path('dynamic_replica'), dset='valid', quick=True,
                                          resolution=(512, 288), aug_crop=16, z_far=80)
    raise ValueError(name)


@pytest.mark.gpu
@pytest.mark.data
@pytest.mark.slow
@pytest.mark.parametrize('name', ['sintel', 'kitti', 'tartanair', 'spring', 'dynamic_replica'])
def test_overfit_stereo(name):
    require_cuda()
    from dust3r.losses import ConfLoss, L21
    from stereo import register
    from stereo.losses import StereoRegr3D_ScaleShiftInv
    register()

    criterion = ConfLoss(StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis'), alpha=0.2)
    first, final = overfit(_build(name), criterion)
    print(f'[{name}] initial={first:.4f} final={final:.4f} reduction={100 * (1 - final / first):.1f}%')
    assert final < first, f'{name}: loss did not decrease ({first:.4f} -> {final:.4f})'

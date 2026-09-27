# tests/test_overfit_cross_consistency.py
import argparse
import numpy as np
import torch
from stereo import register
register()

from stereo.losses import CrossConsistencyLoss
from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
from dust3r.utils.device import todevice
from torch.utils.data import default_collate
from dust3r.model import AsymmetricCroCo3DStereo, inf

MODEL_STR = ("AsymmetricCroCo3DStereo(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', "
             "img_size=(512, 512), head_type='dpt', output_mode='pts3d', depth_mode=('exp', -inf, inf), conf_mode=('exp', 1, inf), "
             "enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12, freeze='encoder')")


def load_model(args, device):
    model = eval(args.model).to(device)
    if args.pretrained and not args.resume:
        ckpt = torch.load(args.pretrained, map_location=device)
        model.load_state_dict(ckpt['model'], strict=False)
        del ckpt
    return model


def test_overfit(name, dataset_cls, dataset_kwargs, use_sky_mask, n_pairs=2,
                  n_iters=1500, lr=1e-4, device='cuda', seed=0):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); np.random.seed(seed)

    print(f"\n{'=' * 20} {name} (sky_mask={use_sky_mask}, seed={seed}) {'=' * 20}")
    ds = dataset_cls(**dataset_kwargs)
    batch = [tuple(ds[i]) for i in range(min(n_pairs, len(ds)))]
    view1, view2 = todevice(default_collate(batch), device)

    args = argparse.Namespace(model=MODEL_STR, pretrained=None, resume=False)
    model = load_model(args, device)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()

    criterion = CrossConsistencyLoss(use_sky_mask=use_sky_mask, stereo_only=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    first_loss = None
    for it in range(n_iters):
        opt.zero_grad()
        pred1, pred2 = model(view1, view2)
        loss, _ = criterion(view1, view2, pred1, pred2)
        loss.backward()
        opt.step()
        if first_loss is None:
            first_loss = loss.item()
        if it % 100 == 0:
            print(it, loss.item())

    final = loss.item()
    print(f"[{name}] initial={first_loss:.4f}  final={final:.4f}  "
          f"reduction={100 * (1 - final / max(first_loss, 1e-8)):.1f}%")
    return first_loss, final


if __name__ == '__main__':
    configs = [
        ("Spring", StereoSpringDUSt3R, dict(
            dataset_location='data/spring', quick=True,
            resolution=(512, 288), aug_crop=16, z_far=80)),
        ("TartanAir", StereoTartanAirDUSt3R, dict(
            dataset_location='data/TartanAir', dset='Hard', quick=True,
            resolution=(512, 288), aug_crop=16, z_far=80)),
        ("DynamicReplica", StereoDynamicReplicaDUSt3R, dict(
            dataset_location='data/dr_v2', dset='valid', quick=True,
            resolution=(512, 288), aug_crop=16, z_far=80)),
    ]

    results = {}
    for name, cls, kwargs in configs:
        for use_sky in (True, False):
            results[(name, use_sky)] = test_overfit(name, cls, kwargs, use_sky_mask=use_sky, seed=0)

    print("\n" + "=" * 60)
    for (name, use_sky), (first, final) in results.items():
        print(f"{name:16s} sky_mask={str(use_sky):5s} initial={first:10.4f} final={final:10.4f} "
              f"reduction={100 * (1 - final / max(first, 1e-8)):5.1f}%")
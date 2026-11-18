# tests/test_overfit_geo_stereo.py
import argparse
import torch
from stereo import register
register()

from dust3r.losses import ConfLoss, L21
from stereo.losses import StereoRegr3D_ScaleShiftInv
from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
from stereo.datasets.stereo_sintel import StereoSintelDUSt3R
from stereo.datasets.stereo_kitti import StereoKittiDUSt3R
from dust3r.utils.device import todevice
from torch.utils.data import default_collate
from dust3r.model import AsymmetricCroCo3DStereo, inf

MODEL_STR = ("AsymmetricCroCo3DStereo(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', "
             "img_size=(512, 512), head_type='dpt', output_mode='pts3d', depth_mode=('exp', -inf, inf), conf_mode=('exp', 1, inf), "
             "enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12, freeze='encoder')")


def load_model(args, device):
    print('Loading model: {:s}'.format(args.model))
    model = eval(args.model)
    model.to(device)
    model_without_ddp = model
    if args.pretrained and not args.resume:
        print('Loading pretrained: ', args.pretrained)
        ckpt = torch.load(args.pretrained, map_location=device)
        print(model.load_state_dict(ckpt['model'], strict=False))
        del ckpt
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=True, static_graph=True)
        model_without_ddp = model.module
    return model, model_without_ddp


def test_overfit(name, dataset_cls, dataset_kwargs, n_pairs=2, n_iters=1500, lr=1e-4,
                  device='cuda', unfreeze_all=True, seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # the seed is fixed
    import numpy as np
    np.random.seed(seed)

    print(f"\n{'=' * 20} {name} (seed={seed}) {'=' * 20}")
    ds = dataset_cls(**dataset_kwargs)
    batch = [tuple(ds[i]) for i in range(min(n_pairs, len(ds)))]
    view1, view2 = todevice(default_collate(batch), device)

    args = argparse.Namespace(
        model=MODEL_STR,
        pretrained=None,   # from scratch, intentionally
        resume=False,
        distributed=False,
    )
    model, _ = load_model(args, device)
    if unfreeze_all:
        for p in model.parameters():
            p.requires_grad_(True)
    model.train()

    criterion = ConfLoss(StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis'), alpha=0.2)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    first_loss = None
    for it in range(n_iters):
        opt.zero_grad()
        pred1, pred2 = model(view1, view2)
        loss, details = criterion(view1, view2, pred1, pred2)
        loss.backward()
        opt.step()
        if first_loss is None:
            first_loss = loss.item()
        if it % 100 == 0:
            print(it, loss.item())

    final = loss.item()
    print(f"[{name}] initial={first_loss:.4f}  final={final:.4f}  "
          f"reduction={100 * (1 - final / first_loss):.1f}%")
    return first_loss, final


if __name__ == '__main__':
    configs = [
        ("Sintel", StereoSintelDUSt3R, dict(
            dataset_location='data/sintel_stereo/training',
            dset='clean',            # 'clean' ou 'final'
            frame_step=2,            # cohérent avec Spring/TartanAir
            resolution=(512, 288),   # Sintel natif = 1024x436, 512x288 est dans la même famille
            aug_crop=16,
            z_far=80)),
        ("Kitti", StereoKittiDUSt3R, dict(
            dataset_location='data/kitti_stereo_2015/training',
            dset='',                 # unused, gardé pour cohérence CLI
            disp_type='occ',         # 'occ' = tous les pixels GT, 'noc' = non-occluded seulement
            img_frame='10',          # suffixe image : <id>_10.png
            frame_step=10,           # KITTI a beaucoup de paires, sous-échantillonner
            resolution=(512, 160),
            aug_crop=16,
            z_far=80)),
        ("TartanAir", StereoTartanAirDUSt3R, dict(
            dataset_location='data/TartanAir', dset='Hard', quick=True,
            resolution=(512, 288), aug_crop=16, z_far=80)),
        ("Spring", StereoSpringDUSt3R, dict(
            dataset_location='data/spring', quick=True,
            resolution=(512, 288), aug_crop=16, z_far=80)),
        ("DynamicReplica", StereoDynamicReplicaDUSt3R, dict(
            dataset_location='data/dr_v2', dset='valid', quick=True,
            resolution=(512, 288), aug_crop=16, z_far=80))        
        
    ]

    results = {}
    for name, cls, kwargs in configs:
        results[name] = test_overfit(name, cls, kwargs, seed=0)
        
    print("\n" + "=" * 50)
    for name, (first, final) in results.items():
        print(f"{name:16s} initial={first:10.4f}  final={final:10.4f}  "
              f"reduction={100 * (1 - final / first):5.1f}%")
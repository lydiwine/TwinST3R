# tests/check_sky_overlap.py
"""
Diagnostic (sans modèle, CPU) : le sky mask exclut-il des pixels que valid_mask
n'exclut pas déjà ?

Pour chaque dataset et chaque vue, sur N_PAIRS paires réparties sur le dataset :
    - ciel            : part de pixels marqués sky_mask
    - valid & ciel    : part de pixels à la fois valid_mask et sky_mask
                        (= pixels que le sky mask retire EN PLUS de valid_mask)
    - ciel gardé      : (valid & ciel) / ciel. 0% => le sky mask est redondant
                        avec valid_mask sur ces paires.

Les kwargs des datasets sont ceux de tests/test_overfit_cross_consistency.py.
"""
import numpy as np
from stereo import register
register()

from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
from torch.utils.data import default_collate

N_PAIRS = 16

CONFIGS = [
    ("Spring", StereoSpringDUSt3R, dict(
        dataset_location='data/spring', quick=True,
        resolution=(512, 288), aug_crop=16, z_far=800)),
    ("TartanAir", StereoTartanAirDUSt3R, dict(
        dataset_location='data/TartanAir', dset='Hard', quick=True,
        resolution=(512, 288), aug_crop=16, z_far=800)),
    ("DynamicReplica", StereoDynamicReplicaDUSt3R, dict(
        dataset_location='data/dr_v2', dset='valid', quick=True,
        resolution=(512, 288), aug_crop=16, z_far=800)),
]


def main():
    print(f"{'dataset':16s} {'vue':5s} {'ciel':>9s} {'valid&ciel':>11s} {'ciel garde':>11s}")
    for name, cls, kwargs in CONFIGS:
        try:
            ds = cls(**kwargs)
            idx = np.unique(np.linspace(0, len(ds) - 1, min(N_PAIRS, len(ds))).astype(int))
            batch = default_collate([tuple(ds[int(i)]) for i in idx])
        except Exception as e:  # dataset absent, etc. : on continue avec les autres
            print(f"{name:16s} ERREUR : {type(e).__name__}: {e}")
            continue
        for v, view in enumerate(batch, start=1):
            sm, vm = view.get('sky_mask'), view.get('valid_mask')
            if sm is None or vm is None:
                print(f"{name:16s} view{v} sky_mask={'absent' if sm is None else 'ok'} "
                      f"valid_mask={'absent' if vm is None else 'ok'}")
                continue
            sky = float(sm.bool().float().mean())
            both = float((sm.bool() & vm.bool()).float().mean())
            kept = f"{both / sky:.2%}" if sky > 0 else "n/a"
            print(f"{name:16s} view{v} {sky:9.4%} {both:11.4%} {kept:>11s}   ({len(idx)} paires)")


if __name__ == '__main__':
    main()
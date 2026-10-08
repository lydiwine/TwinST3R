# tests/analyze_depth.py
"""Depth percentiles per dataset, to calibrate the sky mask thresholds.
Run: python -m tests.analyze_depth --n_samples 50 --seed 0
"""
import argparse
import numpy as np


def build_datasets():
    from stereo.datasets.stereo_spring import StereoSpringDUSt3R
    from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
    from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
    from stereo.datasets.stereo_sintel import StereoSintelDUSt3R
    from stereo.datasets.stereo_kitti import StereoKittiDUSt3R
    return {
        'Spring': StereoSpringDUSt3R(
            dataset_location='data/spring', dset='', frame_step=2,
            resolution=(512, 288), aug_crop=16, z_far=80),
        'TartanAir': StereoTartanAirDUSt3R(
            dataset_location='data/TartanAir', dset='Hard', frame_step=2,
            resolution=(512, 384), aug_crop=16),
        'DynamicReplica': StereoDynamicReplicaDUSt3R(
            dataset_location='data/dr_v2', dset='valid', frame_step=10,
            resolution=(512, 288), aug_crop=16, z_far=80),
        'Sintel': StereoSintelDUSt3R(
            dataset_location='data/sintel_stereo/training',
            dset='clean',            # 'clean' ou 'final'
            frame_step=2,            # cohérent avec Spring/TartanAir
            resolution=(512, 288),   # Sintel natif = 1024x436, 512x288 est dans la même famille
            aug_crop=16,
            z_far=80),
        'Kitti': StereoKittiDUSt3R(
            dataset_location='data/kitti_stereo_2015/training',
            dset='',                 # unused, gardé pour cohérence CLI
            disp_type='occ',         # 'occ' = tous les pixels GT, 'noc' = non-occluded seulement
            img_frame='10',          # suffixe image : <id>_10.png
            frame_step=10,           # KITTI a beaucoup de paires, sous-échantillonner
            resolution=(512, 160),
            aug_crop=16,
            z_far=80)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    datasets = build_datasets()

    for name, ds in datasets.items():
        n = len(ds)
        idxs = np.sort(rng.choice(n, size=min(args.n_samples, n), replace=False))
        all_d = []
        frac_invalid = []
        for i in idxs:
            views = ds[int(i)]
            for v in views:
                d = np.asarray(v['depthmap'], dtype=np.float32)
                assert d.ndim == 2
                all_d.append(d.ravel())
                frac_invalid.append(float((~(np.isfinite(d) & (d > 0))).mean()))
        d = np.concatenate(all_d)
        d = d[np.isfinite(d) & (d > 0)]
        if d.size == 0:
            print(f"{name}: no valid depth")
            continue
        p = np.percentile(d, [50, 60, 75, 80, 90, 99, 99.9])
        print(f"\n=== {name} ({len(idxs)} pairs, {d.size} valid pixels) ===")
        print(f"  p50   = {p[0]:10.3f}")
        print(f"  p60   = {p[1]:10.3f}")
        print(f"  p75   = {p[2]:10.3f}")
        print(f"  p80   = {p[3]:10.3f}")
        print(f"  p90   = {p[4]:10.3f}")
        print(f"  p99   = {p[5]:10.3f}")
        print(f"  p99.9 = {p[6]:10.3f}")
        print(f"  max   = {d.max():10.3f}")
        print(f"  frac invalid (mean) = {np.mean(frac_invalid):.3f}")


if __name__ == '__main__':
    main()
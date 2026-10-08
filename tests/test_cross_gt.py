# tests/test_cross_gt_floor.py
"""
Test A : plancher GT.

Calcule L_cross en remplaçant X_pred par X_gt dans la formule.
Sur les 3 datasets (Spring, TartanAir, DynamicReplica), sur N batches.

Attendu :
  - Sur DynamicReplica / TartanAir (synthétiques, warp propre) : L_cross^GT ≈ 0
  - Sur Spring (réel, occlusions, interpolation) : L_cross^GT peut être non nul

Sortie : un fichier texte par dataset dans runs/cross_gt/

Usage :
    python -m tests.test_cross_gt_floor
    python -m tests.test_cross_gt_floor --dataset Spring --n_batches 20
"""
import argparse
import os
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import default_collate

from stereo import register
register()

from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
from dust3r.utils.device import todevice
from dust3r.utils.geometry import inv, geotrf
from stereo.utils import compute_disparity_from_depth, warp_to_reference


# ===========================================================================
# CONFIG
# ===========================================================================
N_BATCHES = 20          # nombre de paires à tester par dataset
DEVICE = "cuda"
OUTPUT_DIR = "runs/cross_gt"


# ===========================================================================
# Config datasets
# ===========================================================================
DATASET_CONFIGS = {
    "Spring": (StereoSpringDUSt3R, dict(
        dataset_location='data/spring', quick=True,
        resolution=(512, 288), aug_crop=16, z_far=80)),
    "TartanAir": (StereoTartanAirDUSt3R, dict(
        dataset_location='data/TartanAir', dset='Hard', quick=True,
        resolution=(512, 288), aug_crop=16, z_far=80)),
    "DynamicReplica": (StereoDynamicReplicaDUSt3R, dict(
        dataset_location='data/dr_v2', dset='valid', quick=True,
        resolution=(512, 288), aug_crop=16, z_far=80)),
}


# ===========================================================================
# Calcul de L_cross avec X_gt au lieu de X_pred
# ===========================================================================
def cross_gt_floor(gt1, gt2, use_sky_mask=True, eps=1e-6):
    """Calcule L_cross en remplaçant X_pred par X_gt.

    Reproduit exactement la formule de L_cross_consistency, sauf que :
      X1_pred <- X1_gt (points GT vue 1, dans repère caméra 1)
      X2_pred <- X2_gt (points GT vue 2, dans repère caméra 1)

    Retourne un dict avec plusieurs variantes et métriques de diagnostic.
    """
    # --- Points GT dans le repère caméra 1 (même convention que StereoMetricMixin) ---
    in_camera1 = inv(gt1['camera_pose'])
    X1_gt = geotrf(in_camera1, gt1['pts3d'])          # (B, H, W, 3)
    X2_gt = geotrf(in_camera1, gt2['pts3d'])          # (B, H, W, 3)

    valid1 = gt1['valid_mask'].clone()
    valid2 = gt2['valid_mask'].clone()

    if use_sky_mask:
        sky1 = gt1.get('sky_mask')
        sky2 = gt2.get('sky_mask')
        if sky1 is not None:
            valid1 = valid1 & (~sky1.bool())
        if sky2 is not None:
            valid2 = valid2 & (~sky2.bool())

    # --- Disparité dérivée de la GT (comme dans L_cross_consistency) ---
    depth1 = X1_gt[..., 2]                            # profondeur GT vue 1
    rel = inv(gt1['camera_pose']) @ gt2['camera_pose']
    baseline = rel[:, 0, 3]                           # (B,)
    fx = gt1['camera_intrinsics'][:, 0, 0]            # (B,)

    disp = compute_disparity_from_depth(depth1, baseline, fx, eps=eps)

    # --- Warp de X2_gt vers le repère vue 1 ---
    X2_gt_warped, in_bounds = warp_to_reference(X2_gt, disp)

    # --- Masque de validité final ---
    valid = valid1 & in_bounds
    if use_sky_mask:
        sky1 = gt1.get('sky_mask')
        if sky1 is not None:
            valid = valid & (~sky1.bool())

    # --- Distance entre points GT correspondants ---
    dist = torch.norm(X1_gt - X2_gt_warped, dim=-1)   # (B, H, W)

    # --- Métriques ---
    valid_f = valid.float()
    n_valid = valid_f.sum().clamp(min=1.0)

    # 1) L_cross^GT simple : moyenne des distances sur pixels valides
    L_gt_mean = (dist * valid_f).sum() / n_valid

    # 2) L_cross^GT médiane (plus robuste aux outliers)
    dist_valid = dist[valid]
    L_gt_median = dist_valid.median() if dist_valid.numel() > 0 else torch.tensor(0.0)

    # 3) L_cross^GT relative : dist / Z_gt (profondeur de la vue 1)
    Z1 = X1_gt[..., 2].abs().clamp(min=1e-6)
    dist_rel = dist / Z1
    L_gt_mean_rel = (dist_rel * valid_f).sum() / n_valid
    dist_rel_valid = dist_rel[valid]
    L_gt_median_rel = dist_rel_valid.median() if dist_rel_valid.numel() > 0 else torch.tensor(0.0)

    # 4) Échelles (pour diagnostic)
    mean_X1 = X1_gt.norm(dim=-1)[valid].mean() if valid.any() else torch.tensor(0.0)
    mean_X2_w = X2_gt_warped.norm(dim=-1)[valid].mean() if valid.any() else torch.tensor(0.0)
    mean_Z1 = Z1[valid].mean() if valid.any() else torch.tensor(0.0)

    # 5) Stats sur les distances valides
    if dist_valid.numel() > 0:
        p50 = dist_valid.quantile(0.50).item()
        p90 = dist_valid.quantile(0.90).item()
        p99 = dist_valid.quantile(0.99).item()
        dmax = dist_valid.max().item()
    else:
        p50 = p90 = p99 = dmax = 0.0

    # 6) Nombre de pixels valides et pourcentage
    n_valid_int = int(valid_f.sum().item())
    n_total = valid.numel()
    pct_valid = 100.0 * n_valid_int / max(n_total, 1)

    return {
        'L_gt_mean': L_gt_mean.item(),
        'L_gt_median': L_gt_median.item() if torch.is_tensor(L_gt_median) else L_gt_median,
        'L_gt_mean_rel': L_gt_mean_rel.item(),
        'L_gt_median_rel': L_gt_median_rel.item() if torch.is_tensor(L_gt_median_rel) else L_gt_median_rel,
        'mean_X1': mean_X1.item(),
        'mean_X2_warped': mean_X2_w.item(),
        'mean_Z1': mean_Z1.item(),
        'p50_dist': p50,
        'p90_dist': p90,
        'p99_dist': p99,
        'max_dist': dmax,
        'n_valid': n_valid_int,
        'pct_valid': pct_valid,
        # Variantes sans GT pour comparaison
        'n_total': n_total,
    }


# ===========================================================================
# Run sur un dataset
# ===========================================================================
def run_one_dataset(name, dataset_cls, dataset_kwargs, n_batches, device):
    print(f"\n{'=' * 100}")
    print(f"Test A -- plancher GT -- Dataset: {name} -- {n_batches} batches")
    print(f"{'=' * 100}")

    ds = dataset_cls(**dataset_kwargs)
    n_avail = min(n_batches, len(ds))
    print(f"  dataset size: {len(ds)}  ->  using {n_avail} pairs")

    rows = []
    for i in range(n_avail):
        batch = [tuple(ds[i])]
        gt1, gt2 = todevice(default_collate(batch), device)
        gt1, gt2 = gt1, gt2

        with torch.no_grad():
            m = cross_gt_floor(gt1, gt2, use_sky_mask=True)

        m['idx'] = i
        rows.append(m)

        if i % 5 == 0:
            print(f"  [{i:3d}/{n_avail}] "
                  f"L_gt_mean={m['L_gt_mean']:.4f}  "
                  f"L_gt_median={m['L_gt_median']:.4f}  "
                  f"L_gt_mean_rel={m['L_gt_mean_rel']:.4e}  "
                  f"pct_valid={m['pct_valid']:.1f}%  "
                  f"mean_Z1={m['mean_Z1']:.2f}")

    return rows


# ===========================================================================
# Écriture du rapport
# ===========================================================================
def write_report(path, dataset_name, rows, n_batches):
    keys_numeric = ['L_gt_mean', 'L_gt_median', 'L_gt_mean_rel', 'L_gt_median_rel',
                    'mean_X1', 'mean_X2_warped', 'mean_Z1',
                    'p50_dist', 'p90_dist', 'p99_dist', 'max_dist',
                    'pct_valid']

    with open(path, 'w') as f:
        f.write("=" * 120 + "\n")
        f.write(f"Test A -- plancher GT -- Dataset: {dataset_name}\n")
        f.write("=" * 120 + "\n")
        f.write(f"  n_batches  : {n_batches}\n")
        f.write(f"  Formule    : L_cross^GT = mean_p M_valid(p) * ||X1_gt(p) - X2_gt(p-d(p))||\n")
        f.write(f"  Attendu    : ~0 hors occlusions / interpolation\n")
        f.write("=" * 120 + "\n\n")

        # Tableau détaillé
        f.write(f"{'idx':>4}  "
                f"{'L_mean':>10}  {'L_med':>10}  "
                f"{'L_mean_rel':>12}  {'L_med_rel':>12}  "
                f"{'p50':>8}  {'p90':>8}  {'p99':>8}  {'max':>8}  "
                f"{'pct_valid':>10}  {'mean_Z1':>10}\n")
        f.write("-" * 130 + "\n")
        for r in rows:
            f.write(f"{r['idx']:>4d}  "
                    f"{r['L_gt_mean']:>10.4f}  {r['L_gt_median']:>10.4f}  "
                    f"{r['L_gt_mean_rel']:>12.4e}  {r['L_gt_median_rel']:>12.4e}  "
                    f"{r['p50_dist']:>8.4f}  {r['p90_dist']:>8.4f}  "
                    f"{r['p99_dist']:>8.4f}  {r['max_dist']:>8.4f}  "
                    f"{r['pct_valid']:>9.2f}%  {r['mean_Z1']:>10.2f}\n")

        # Résumé statistique
        f.write("\n" + "=" * 120 + "\n")
        f.write("RÉSUMÉ\n")
        f.write("=" * 120 + "\n")
        for k in keys_numeric:
            vals = np.array([r[k] for r in rows])
            f.write(f"  {k:20s} : "
                    f"mean={vals.mean():>12.4e}  "
                    f"std={vals.std():>12.4e}  "
                    f"min={vals.min():>12.4e}  "
                    f"max={vals.max():>12.4e}\n")

        # Interprétation automatique
        L_mean_avg = np.mean([r['L_gt_mean'] for r in rows])
        L_mean_rel_avg = np.mean([r['L_gt_mean_rel'] for r in rows])
        Z_avg = np.mean([r['mean_Z1'] for r in rows])

        f.write("\n" + "=" * 120 + "\n")
        f.write("INTERPRÉTATION\n")
        f.write("=" * 120 + "\n")
        f.write(f"  L_cross^GT moyen (absolu) : {L_mean_avg:.4f} unités  (profondeur moyenne = {Z_avg:.2f})\n")
        f.write(f"  L_cross^GT moyen (relatif): {L_mean_rel_avg:.4e}  (= L/Z)\n\n")

        # Seuils heuristiques
        if L_mean_rel_avg < 1e-3:
            verdict = "EXCELLENT : L_cross^GT ≈ 0 (warp + disparité corrects)"
        elif L_mean_rel_avg < 1e-2:
            verdict = "BON : L_cross^GT faible (< 1% de Z), warp correct"
        elif L_mean_rel_avg < 5e-2:
            verdict = "MOYEN : L_cross^GT non négligeable, problème possible dans le warp"
        else:
            verdict = "MAUVAIS : L_cross^GT élevé, warp/disparité probablement incorrects"

        f.write(f"  Verdict : {verdict}\n\n")
        f.write("  Rappel :\n")
        f.write("    - Si L_cross^GT ≈ 0 -> la formule et le warp sont corrects.\n")
        f.write("      L'explosion de L_cross pendant l'entraînement vient donc de l'optimisation.\n")
        f.write("    - Si L_cross^GT > 0 significatif -> le problème est dans le warp/disparité,\n")
        f.write("      indépendamment de l'optimisation.\n")


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--n_batches', type=int, default=N_BATCHES)
    parser.add_argument('--device', type=str, default=DEVICE)
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else list(DATASET_CONFIGS.keys())

    os.makedirs(args.output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for ds_name in datasets:
        ds_cls, ds_kwargs = DATASET_CONFIGS[ds_name]
        rows = run_one_dataset(ds_name, ds_cls, ds_kwargs,
                                args.n_batches, args.device)

        out_path = os.path.join(args.output_dir,
                                f"cross_gt_{ds_name}_{ts}.txt")
        write_report(out_path, ds_name, rows, args.n_batches)
        print(f"\nRapport écrit : {out_path}")


if __name__ == '__main__':
    main()
# tests/test_scale.py
"""
Test B : échelle des prédictions vs GT.

Pour chaque sonde, calcule :
  - mean||X_pred||, mean||X_gt||, ratio
  - mean_Z1_pred, mean_Z1_gt
  - L_cross absolu, L_cross relatif (divisé par Z_gt), L_cross normalisé (divisé par mean||X_gt||)

But : distinguer un artefact d'échelle (les prédictions "grandissent" en mètres,
ce qui gonfle L_cross mécaniquement) d'une vraie dégradation de cohérence.

Protocole :
  - Charger un modèle Monst3r (init aléatoire ou checkpoint)
  - Faire un forward sur N batches
  - Logger les métriques à chaque batch
  - Optionnel : répéter après K steps d'entraînement pour voir la dérive

Usage :
    python -m tests.test_scale --dataset Spring --n_batches 20
    python -m tests.test_scale --dataset Spring --n_batches 20 --train_steps 500
"""
import argparse
import os
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import default_collate

from stereo import register
register()

from dust3r.losses import ConfLoss, L21
from stereo.losses import StereoRegr3D_ScaleShiftInv
from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
from dust3r.utils.device import todevice
from dust3r.utils.geometry import inv, geotrf
from dust3r.inference import get_pred_pts3d
from stereo.utils import compute_disparity_from_depth, warp_to_reference
from dust3r.model import AsymmetricCroCo3DStereo, inf


# ===========================================================================
# CONFIG
# ===========================================================================
N_BATCHES = 20
TRAIN_STEPS = 0      # 0 = pas d'entraînement, juste mesurer à l'init
PROBE_EVERY = 100    # si train_steps > 0, mesurer tous les 100 steps
LR = 1e-4
DEVICE = "cuda"
OUTPUT_DIR = "runs/scale"


# ===========================================================================
# Config datasets + modèle
# ===========================================================================
MODEL_STR = ("AsymmetricCroCo3DStereo(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', "
             "img_size=(512, 512), head_type='dpt', output_mode='pts3d', depth_mode=('exp', -inf, inf), conf_mode=('exp', 1, inf), "
             "enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12, freeze='encoder')")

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
# Helpers
# ===========================================================================
def load_model(device):
    model = eval(MODEL_STR)
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    return model


def _normalize_output(out):
    if isinstance(out, tuple):
        return out[0]
    return out


# ===========================================================================
# Calcul des métriques d'échelle
# ===========================================================================
def compute_scale_metrics(gt1, gt2, pred1, pred2, use_sky_mask=True, eps=1e-6):
    """Calcule les métriques d'échelle et les L_cross absolu / relatif / normalisé.

    X_pred : points prédits, dans le repère caméra 1
    X_gt   : points GT, dans le repère caméra 1
    """
    # --- Prédictions ---
    X1_pred = get_pred_pts3d(gt1, pred1, use_pose=False)   # (B, H, W, 3)
    X2_pred = get_pred_pts3d(gt2, pred2, use_pose=True)    # (B, H, W, 3)

    # --- GT ---
    in_camera1 = inv(gt1['camera_pose'])
    X1_gt = geotrf(in_camera1, gt1['pts3d'])
    X2_gt = geotrf(in_camera1, gt2['pts3d'])

    # --- Masques ---
    valid1 = gt1['valid_mask'].clone()
    valid2 = gt2['valid_mask'].clone()
    if use_sky_mask:
        sky1 = gt1.get('sky_mask')
        sky2 = gt2.get('sky_mask')
        if sky1 is not None:
            valid1 = valid1 & (~sky1.bool())
        if sky2 is not None:
            valid2 = valid2 & (~sky2.bool())

    # --- Disparité dérivée de la GT (comme dans L_cross) ---
    depth1_gt = X1_gt[..., 2]
    rel = inv(gt1['camera_pose']) @ gt2['camera_pose']
    baseline = rel[:, 0, 3]
    fx = gt1['camera_intrinsics'][:, 0, 0]
    disp = compute_disparity_from_depth(depth1_gt, baseline, fx, eps=eps)

    # --- Warp des prédictions vue 2 vers vue 1 ---
    X2_pred_warped, in_bounds_pred = warp_to_reference(X2_pred, disp)
    X2_gt_warped, in_bounds_gt = warp_to_reference(X2_gt, disp)

    # --- Masque final (utilise in_bounds du GT comme référence) ---
    valid = valid1 & in_bounds_gt
    if use_sky_mask:
        sky1 = gt1.get('sky_mask')
        if sky1 is not None:
            valid = valid & (~sky1.bool())

    valid_f = valid.float()
    n_valid = valid_f.sum().clamp(min=1.0)

    if n_valid.item() < 10:
        return None  # pas assez de pixels valides

    # --- Moyennes des normes (sur pixels valides) ---
    norm_X1_pred = X1_pred.norm(dim=-1)      # (B, H, W)
    norm_X2_pred_w = X2_pred_warped.norm(dim=-1)
    norm_X1_gt = X1_gt.norm(dim=-1)
    norm_X2_gt_w = X2_gt_warped.norm(dim=-1)

    mean_X1_pred = (norm_X1_pred * valid_f).sum() / n_valid
    mean_X2_pred_w = (norm_X2_pred_w * valid_f).sum() / n_valid
    mean_X1_gt = (norm_X1_gt * valid_f).sum() / n_valid
    mean_X2_gt_w = (norm_X2_gt_w * valid_f).sum() / n_valid

    # --- Profondeurs moyennes ---
    Z1_pred = X1_pred[..., 2].abs()
    Z1_gt = X1_gt[..., 2].abs().clamp(min=eps)
    mean_Z1_pred = (Z1_pred * valid_f).sum() / n_valid
    mean_Z1_gt = (Z1_gt * valid_f).sum() / n_valid

    # --- Ratio d'échelle (médiane sur les pixels valides) ---
    ratio_pred_gt = norm_X1_pred / norm_X1_gt.clamp(min=eps)
    ratio_pred_gt_valid = ratio_pred_gt[valid]
    median_ratio = ratio_pred_gt_valid.median() if ratio_pred_gt_valid.numel() > 0 else torch.tensor(0.0)

    # --- L_cross prédit (absolu) ---
    dist_pred = torch.norm(X1_pred - X2_pred_warped, dim=-1)
    L_cross_abs = (dist_pred * valid_f).sum() / n_valid

    # --- L_cross prédit (relatif à Z_gt) ---
    dist_pred_rel = dist_pred / Z1_gt
    L_cross_rel = (dist_pred_rel * valid_f).sum() / n_valid

    # --- L_cross prédit (normalisé par mean||X_gt||) ---
    L_cross_norm = L_cross_abs / mean_X1_gt.clamp(min=eps)

    # --- L_cross GT pour comparaison (plancher) ---
    dist_gt = torch.norm(X1_gt - X2_gt_warped, dim=-1)
    L_cross_gt_abs = (dist_gt * valid_f).sum() / n_valid
    L_cross_gt_rel = ((dist_gt / Z1_gt) * valid_f).sum() / n_valid

    return {
        'mean_X1_pred': mean_X1_pred.item(),
        'mean_X2_pred_w': mean_X2_pred_w.item(),
        'mean_X1_gt': mean_X1_gt.item(),
        'mean_X2_gt_w': mean_X2_gt_w.item(),
        'mean_Z1_pred': mean_Z1_pred.item(),
        'mean_Z1_gt': mean_Z1_gt.item(),
        'median_ratio_pred_gt': median_ratio.item(),
        'L_cross_abs': L_cross_abs.item(),
        'L_cross_rel': L_cross_rel.item(),
        'L_cross_norm': L_cross_norm.item(),
        'L_cross_gt_abs': L_cross_gt_abs.item(),
        'L_cross_gt_rel': L_cross_gt_rel.item(),
        'pct_valid': 100.0 * n_valid.item() / valid.numel(),
    }


# ===========================================================================
# Run sur un dataset
# ===========================================================================
def run_one_dataset(name, dataset_cls, dataset_kwargs, n_batches, train_steps,
                    probe_every, device):
    print(f"\n{'=' * 110}")
    print(f"Test B -- échelle -- Dataset: {name} -- {n_batches} batches -- train_steps={train_steps}")
    print(f"{'=' * 110}")

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)

    ds = dataset_cls(**dataset_kwargs)
    n_avail = min(n_batches, len(ds))

    # Batch d'entraînement (2 premiers) + batches de sonde
    train_batch = [tuple(ds[i]) for i in range(2)]
    view1_tr, view2_tr = todevice(default_collate(train_batch), device)

    # Batches de sonde
    probe_batch_raw = [tuple(ds[i]) for i in range(2, 2 + n_avail)]
    probe_batches = [todevice(default_collate([b]), device) for b in probe_batch_raw]

    model = load_model(device)

    L_geo_fn = ConfLoss(StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis'), alpha=0.2)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)

    # --- Mesure initiale ---
    def measure_all():
        model.eval()
        rows = []
        with torch.no_grad():
            for i, (v1, v2) in enumerate(probe_batches):
                pred1, pred2 = model(v1, v2)
                m = compute_scale_metrics(v1, v2, pred1, pred2, use_sky_mask=True)
                if m is not None:
                    m['idx'] = i
                    rows.append(m)
        model.train()
        return rows

    all_rows = []  # liste de (step, row)

    # Step 0 : mesure initiale
    rows0 = measure_all()
    for r in rows0:
        all_rows.append({'step': 0, **r})
    if rows0:
        r = rows0[0]
        print(f"  [step 0] ratio={r['median_ratio_pred_gt']:.4f}  "
              f"L_abs={r['L_cross_abs']:.4f}  L_rel={r['L_cross_rel']:.4e}  "
              f"L_gt_abs={r['L_cross_gt_abs']:.4f}  pct_valid={r['pct_valid']:.1f}%")

    # --- Entraînement + mesures ---
    if train_steps > 0:
        for step in range(1, train_steps + 1):
            opt.zero_grad(set_to_none=True)
            p1, p2 = model(view1_tr, view2_tr)
            L_geo = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2))
            L_geo.backward()
            opt.step()
            del p1, p2, L_geo

            if step % probe_every == 0:
                rows = measure_all()
                for r in rows:
                    all_rows.append({'step': step, **r})
                if rows:
                    r = rows[0]
                    print(f"  [step {step}] ratio={r['median_ratio_pred_gt']:.4f}  "
                          f"L_abs={r['L_cross_abs']:.4f}  L_rel={r['L_cross_rel']:.4e}  "
                          f"L_gt_abs={r['L_cross_gt_abs']:.4f}  pct_valid={r['pct_valid']:.1f}%")

    del model, opt, view1_tr, view2_tr, probe_batches
    torch.cuda.empty_cache()

    return all_rows


# ===========================================================================
# Écriture du rapport
# ===========================================================================
def write_report(path, dataset_name, rows, train_steps, n_batches):
    with open(path, 'w') as f:
        f.write("=" * 130 + "\n")
        f.write(f"Test B -- échelle -- Dataset: {dataset_name}\n")
        f.write("=" * 130 + "\n")
        f.write(f"  n_batches    : {n_batches}\n")
        f.write(f"  train_steps  : {train_steps}\n")
        f.write(f"  But          : distinguer artefact d'échelle vs vraie dégradation\n")
        f.write("=" * 130 + "\n\n")

        # Tableau détaillé par step (premier batch de chaque sonde)
        f.write("PREMIER BATCH PAR SONDE\n")
        f.write("-" * 130 + "\n")
        header = (f"{'step':>6}  {'idx':>4}  "
                  f"{'mean||X1p||':>12}  {'mean||X1gt||':>13}  {'ratio_med':>10}  "
                  f"{'L_abs':>10}  {'L_rel':>12}  {'L_norm':>10}  "
                  f"{'L_gt_abs':>10}  {'L_gt_rel':>12}  {'pct_val':>8}\n")
        f.write(header)
        f.write("-" * 130 + "\n")
        for r in rows:
            f.write(f"{r['step']:>6d}  {r['idx']:>4d}  "
                    f"{r['mean_X1_pred']:>12.4f}  {r['mean_X1_gt']:>13.4f}  "
                    f"{r['median_ratio_pred_gt']:>10.4f}  "
                    f"{r['L_cross_abs']:>10.4f}  {r['L_cross_rel']:>12.4e}  "
                    f"{r['L_cross_norm']:>10.4e}  "
                    f"{r['L_cross_gt_abs']:>10.4f}  {r['L_cross_gt_rel']:>12.4e}  "
                    f"{r['pct_valid']:>7.1f}%\n")

        # Résumé par step (moyennes sur les batches de sonde)
        f.write("\n" + "=" * 130 + "\n")
        f.write("RÉSUMÉ PAR STEP (moyennes sur les batches)\n")
        f.write("=" * 130 + "\n")
        steps = sorted(set(r['step'] for r in rows))
        header2 = (f"{'step':>6}  "
                   f"{'ratio_med':>10}  {'L_abs':>10}  {'L_rel':>12}  "
                   f"{'L_gt_abs':>10}  {'pct_val':>8}  "
                   f"{'mean_Z1_pred':>13}  {'mean_Z1_gt':>12}\n")
        f.write(header2)
        f.write("-" * 130 + "\n")
        for step in steps:
            step_rows = [r for r in rows if r['step'] == step]
            if not step_rows:
                continue
            f.write(f"{step:>6d}  "
                    f"{np.mean([r['median_ratio_pred_gt'] for r in step_rows]):>10.4f}  "
                    f"{np.mean([r['L_cross_abs'] for r in step_rows]):>10.4f}  "
                    f"{np.mean([r['L_cross_rel'] for r in step_rows]):>12.4e}  "
                    f"{np.mean([r['L_cross_gt_abs'] for r in step_rows]):>10.4f}  "
                    f"{np.mean([r['pct_valid'] for r in step_rows]):>7.1f}%  "
                    f"{np.mean([r['mean_Z1_pred'] for r in step_rows]):>13.4f}  "
                    f"{np.mean([r['mean_Z1_gt'] for r in step_rows]):>12.4f}\n")

        # Interprétation
        f.write("\n" + "=" * 130 + "\n")
        f.write("INTERPRÉTATION\n")
        f.write("=" * 130 + "\n")
        if rows:
            ratio_first = np.mean([r['median_ratio_pred_gt'] for r in rows if r['step'] == steps[0]])
            ratio_last = np.mean([r['median_ratio_pred_gt'] for r in rows if r['step'] == steps[-1]])
            L_abs_first = np.mean([r['L_cross_abs'] for r in rows if r['step'] == steps[0]])
            L_abs_last = np.mean([r['L_cross_abs'] for r in rows if r['step'] == steps[-1]])
            L_rel_first = np.mean([r['L_cross_rel'] for r in rows if r['step'] == steps[0]])
            L_rel_last = np.mean([r['L_cross_rel'] for r in rows if r['step'] == steps[-1]])

            f.write(f"  ratio ‖X_pred‖/‖X_gt‖ : {ratio_first:.4f} -> {ratio_last:.4f}  "
                    f"({'stable' if abs(ratio_last - ratio_first) / max(ratio_first, 1e-6) < 0.2 else 'DÉRIVE'})\n")
            f.write(f"  L_cross absolu       : {L_abs_first:.4f} -> {L_abs_last:.4f}  "
                    f"({'stable' if abs(L_abs_last - L_abs_first) / max(L_abs_first, 1e-6) < 0.3 else 'EXPLOSE'})\n")
            f.write(f"  L_cross relatif      : {L_rel_first:.4e} -> {L_rel_last:.4e}  "
                    f"({'stable' if abs(L_rel_last - L_rel_first) / max(L_rel_first, 1e-6) < 0.3 else 'EXPLOSE'})\n\n")

            f.write("  Diagnostic :\n")
            if abs(ratio_last - ratio_first) / max(ratio_first, 1e-6) > 0.5 and L_abs_last > 2 * L_abs_first:
                f.write("    -> ARTEFACT D'ÉCHELLE : les prédictions dérivent en magnitude.\n")
                f.write("    -> Utiliser L_cross relatif (divisé par Z_gt) ou normalisé.\n")
            elif L_rel_last > 2 * L_rel_first:
                f.write("    -> VRAIE DÉGRADATION : L_cross explose même en relatif.\n")
                f.write("    -> La cohérence entre vues se dégrade réellement.\n")
            else:
                f.write("    -> STABLE : pas d'artefact d'échelle, pas de dégradation.\n")


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--n_batches', type=int, default=N_BATCHES)
    parser.add_argument('--train_steps', type=int, default=TRAIN_STEPS)
    parser.add_argument('--probe_every', type=int, default=PROBE_EVERY)
    parser.add_argument('--device', type=str, default=DEVICE)
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    datasets = [args.dataset] if args.dataset else list(DATASET_CONFIGS.keys())

    os.makedirs(args.output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for ds_name in datasets:
        ds_cls, ds_kwargs = DATASET_CONFIGS[ds_name]
        rows = run_one_dataset(ds_name, ds_cls, ds_kwargs,
                                args.n_batches, args.train_steps,
                                args.probe_every, args.device)

        out_path = os.path.join(args.output_dir,
                                f"scale_{ds_name}_{ts}.txt")
        write_report(out_path, ds_name, rows, args.train_steps, args.n_batches)
        print(f"\nRapport écrit : {out_path}")


if __name__ == '__main__':
    main()
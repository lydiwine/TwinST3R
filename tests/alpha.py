# tests/alpha.py
"""
Sonde de gradients pour calibrer alpha dans :
    L_total = L_geo + alpha * L_cross

Protocole :
  - Run (alpha=0 : L_geo seule)
  - 5 batches fixes du dataset, seedés
  - Tous les probe_every steps : mesure L_geo, L_cross, leurs normes de gradient,
    le produit scalaire <g_geo, g_cross>, le cosinus, et alpha_star (option 3) :
        alpha_star = -<g_geo, g_cross> / ||g_cross||^2
    ainsi que ||g_total|| = ||g_geo + alpha_star_clipped * g_cross||
  - Sortie : fichier texte lisible par dataset

Usage :
    python -m tests.alpha
    python -m tests.alpha --dataset Spring
    python -m tests.alpha --train_steps 150 --probe_every 25
"""
import argparse
import os
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import default_collate

from stereo import register
register()

from dust3r.losses import ConfLoss, L21
from stereo.losses import StereoRegr3D_ScaleShiftInv, CrossConsistencyLoss
from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
from dust3r.utils.device import todevice
from dust3r.model import AsymmetricCroCo3DStereo, inf


# ===========================================================================
# CONFIG -- variables clés, faciles à modifier
# ===========================================================================
N_ITERS      = 1500   # budget total de référence
TRAIN_STEPS  = 1500   # durée du run (alpha=0 : L_geo seule)
PROBE_EVERY  = 50     # fréquence de sonde (en steps d'entraînement)

# --- Autres hyperparams ---
N_PROBE_BATCHES = 5
LR = 1e-4
SEED = 0
DEVICE = "cuda"
OUTPUT_DIR = "runs/alpha_probe"

# --- Bornes pour alpha_star_clipped ---
ALPHA_STAR_MIN = 0.0
ALPHA_STAR_MAX = 1.0


# ===========================================================================
# Config datasets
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


def get_shared_params(model):
    """Tous les params entraînables : décodeur + têtes (encodeur est freeze)."""
    return [p for p in model.parameters() if p.requires_grad]


def build_losses():
    """L_geo (ConfLoss + Regr3D) et L_cross (CrossConsistencyLoss)."""
    L_geo = ConfLoss(StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis'), alpha=0.2)
    L_cross = CrossConsistencyLoss(use_sky_mask=True, stereo_only=True)
    return L_geo, L_cross


def _normalize_output(out):
    """ConfLoss et CrossConsistencyLoss retournent (loss, details)."""
    if isinstance(out, tuple):
        return out[0]
    return out


def save_bn_state(model):
    state = {}
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            state[name] = {
                'running_mean': m.running_mean.clone() if m.running_mean is not None else None,
                'running_var': m.running_var.clone() if m.running_var is not None else None,
                'num_batches_tracked': m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None,
            }
    return state


def restore_bn_state(model, state):
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and name in state:
            s = state[name]
            if s['running_mean'] is not None:
                m.running_mean.copy_(s['running_mean'])
            if s['running_var'] is not None:
                m.running_var.copy_(s['running_var'])
            if s['num_batches_tracked'] is not None:
                m.num_batches_tracked.copy_(s['num_batches_tracked'])


# ===========================================================================
# Sonde de gradients
# ===========================================================================
def probe_grad_norms(model, probe_batches, L_geo_fn, L_cross_fn, shared_params, seed):
    """Mesure L_geo, L_cross, leurs normes de gradient, le produit scalaire,
    le cosinus, alpha_star (option 3), alpha_star_clipped, et ||g_total||.

    alpha_star = -<g_geo, g_cross> / ||g_cross||^2
    """
    model.train()
    bn_state = save_bn_state(model)

    # Seed fixe : le bruit Dropout/BN est reproductible d'une sonde à l'autre
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    L_geo_vals, L_cross_vals = [], []
    norm_g_geo_vals, norm_g_cross_vals = [], []
    dot_vals, cos_vals = [], []
    alpha_star_raw_vals, alpha_star_clipped_vals = [], []
    norm_g_total_vals = []

    for view1, view2 in probe_batches:
        # --- L_geo ---
        model.zero_grad(set_to_none=True)
        pred1, pred2 = model(view1, view2)
        L_geo = _normalize_output(L_geo_fn(view1, view2, pred1, pred2))
        g_geo = torch.autograd.grad(L_geo, shared_params, retain_graph=False, allow_unused=True)
        norm_geo = sum(
            (g.norm() ** 2 for g in g_geo if g is not None),
            torch.tensor(0.0, device=L_geo.device)
        ) ** 0.5

        # --- L_cross ---
        model.zero_grad(set_to_none=True)
        pred1, pred2 = model(view1, view2)
        L_cross = _normalize_output(L_cross_fn(view1, view2, pred1, pred2))
        g_cross = torch.autograd.grad(L_cross, shared_params, retain_graph=False, allow_unused=True)
        norm_cross = sum(
            (g.norm() ** 2 for g in g_cross if g is not None),
            torch.tensor(0.0, device=L_cross.device)
        ) ** 0.5

        # --- Produit scalaire <g_geo, g_cross> ---
        # Seulement sur les indices où les DEUX gradients sont non-None
        dot = torch.tensor(0.0, device=L_geo.device)
        for gg, gc in zip(g_geo, g_cross):
            if gg is not None and gc is not None:
                dot = dot + (gg * gc).sum()

        # --- Cosinus ---
        denom_cos = (norm_geo * norm_cross).clamp(min=1e-12)
        cos_sim = dot / denom_cos

        # --- alpha_star (option 3) ---
        alpha_star_raw = -dot / (norm_cross ** 2).clamp(min=1e-12)
        alpha_star_clipped = torch.clamp(alpha_star_raw,
                                          min=ALPHA_STAR_MIN,
                                          max=ALPHA_STAR_MAX)

        # --- ||g_total|| avec alpha_star_clipped ---
        # ||g_geo + alpha * g_cross||^2 = ||g_geo||^2 + 2*a*<g_geo,g_cross> + a^2*||g_cross||^2
        a = alpha_star_clipped
        norm_total_sq = (norm_geo ** 2) + 2 * a * dot + (a ** 2) * (norm_cross ** 2)
        norm_total = torch.sqrt(norm_total_sq.clamp(min=0.0))

        L_geo_vals.append(L_geo.item())
        L_cross_vals.append(L_cross.item())
        norm_g_geo_vals.append(norm_geo.item())
        norm_g_cross_vals.append(norm_cross.item())
        dot_vals.append(dot.item())
        cos_vals.append(cos_sim.item())
        alpha_star_raw_vals.append(alpha_star_raw.item())
        alpha_star_clipped_vals.append(alpha_star_clipped.item())
        norm_g_total_vals.append(norm_total.item())

    model.zero_grad(set_to_none=True)
    restore_bn_state(model, bn_state)

    L_geo_m = float(np.mean(L_geo_vals))
    L_cross_m = float(np.mean(L_cross_vals))
    norm_geo_m = float(np.mean(norm_g_geo_vals))
    norm_cross_m = float(np.mean(norm_g_cross_vals))
    dot_m = float(np.mean(dot_vals))
    cos_m = float(np.mean(cos_vals))
    alpha_raw_m = float(np.mean(alpha_star_raw_vals))
    alpha_clip_m = float(np.mean(alpha_star_clipped_vals))
    norm_total_m = float(np.mean(norm_g_total_vals))

    return {
        'L_geo': L_geo_m,
        'L_cross': L_cross_m,
        'norm_g_geo': norm_geo_m,
        'norm_g_cross': norm_cross_m,
        'ratio_grad': norm_geo_m / max(norm_cross_m, 1e-12),
        'dot': dot_m,
        'cos_sim': cos_m,
        'alpha_star_raw': alpha_raw_m,
        'alpha_star_clipped': alpha_clip_m,
        'norm_g_total': norm_total_m,
        'std_g_geo': float(np.std(norm_g_geo_vals)),
        'std_g_cross': float(np.std(norm_g_cross_vals)),
    }


# ===========================================================================
# Run + sonde
# ===========================================================================
def run_one_dataset(name, dataset_cls, dataset_kwargs,
                    train_steps=TRAIN_STEPS, probe_every=PROBE_EVERY,
                    n_probe_batches=N_PROBE_BATCHES, n_iters=N_ITERS,
                    lr=LR, device=DEVICE, seed=SEED, output_dir=OUTPUT_DIR):
    print(f"\n{'=' * 100}")
    print(f"Dataset: {name}")
    print(f"  n_iters={n_iters}  train_steps={train_steps}  probe_every={probe_every}  "
          f"({train_steps // probe_every + 1} sondes attendues)")
    print(f"{'=' * 100}")

    # Reproductibilité
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    # --- Dataset ---
    ds = dataset_cls(**dataset_kwargs)
    n_train = 2  # comme dans test_overfit (n_pairs=2)
    train_batch = [tuple(ds[i]) for i in range(n_train)]
    view1_tr, view2_tr = todevice(default_collate(train_batch), device)

    probe_batch_raw = [tuple(ds[i]) for i in range(n_train, n_train + n_probe_batches)]
    probe_batches = [todevice(default_collate([b]), device) for b in probe_batch_raw]

    # --- Modèle ---
    model = load_model(device)
    shared_params = get_shared_params(model)
    print(f"Shared params: {len(shared_params)} tensors, "
          f"{sum(p.numel() for p in shared_params):,} elements")

    L_geo_fn, L_cross_fn = build_losses()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    # --- Run (alpha=0 : L_geo seule) ---
    rows = []
    t0 = time.time()
    for step in range(train_steps + 1):
        if step % probe_every == 0:
            probe = probe_grad_norms(model, probe_batches, L_geo_fn, L_cross_fn,
                                     shared_params, seed=seed + step)
            probe['step'] = step
            rows.append(probe)
            print(f"[step {step:5d}] L_geo={probe['L_geo']:.4f}  L_cross={probe['L_cross']:.4f}  "
                  f"||g_geo||={probe['norm_g_geo']:.4e}  ||g_cross||={probe['norm_g_cross']:.4e}  "
                  f"ratio_grad={probe['ratio_grad']:.2f}  cos={probe['cos_sim']:+.3f}  "
                  f"a*={probe['alpha_star_raw']:.3f}  a*_clip={probe['alpha_star_clipped']:.3f}")

        if step == train_steps:
            break
        opt.zero_grad(set_to_none=True)
        pred1, pred2 = model(view1_tr, view2_tr)
        L_geo = _normalize_output(L_geo_fn(view1_tr, view2_tr, pred1, pred2))
        L_geo.backward()
        opt.step()

    elapsed = time.time() - t0
    print(f"Run terminé en {elapsed:.1f}s")

    # --- Écriture du fichier texte ---
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(output_dir, f"{name}_{ts}.txt")
    write_report(out_path, name, rows, n_iters, train_steps, probe_every,
                 n_probe_batches, seed)
    print(f"Rapport écrit : {out_path}")

    return rows


def _fmt_stats(vals):
    """Retourne une string avec mediane / moyenne / min / max / std."""
    v = np.array(vals)
    return (f"    médiane : {np.median(v):.6f}\n"
            f"    moyenne : {v.mean():.6f}\n"
            f"    min     : {v.min():.6f}\n"
            f"    max     : {v.max():.6f}\n"
            f"    std     : {v.std():.6f}\n")


def write_report(path, dataset_name, rows, n_iters, train_steps, probe_every,
                 n_probe_batches, seed):
    with open(path, 'w') as f:
        f.write("=" * 120 + "\n")
        f.write(f"Alpha probe -- Dataset: {dataset_name}\n")
        f.write("=" * 120 + "\n")
        f.write(f"  n_iters          : {n_iters}  (budget total de référence)\n")
        f.write(f"  train_steps      : {train_steps}  ({100 * train_steps / n_iters:.1f}% de n_iters, alpha=0)\n")
        f.write(f"  probe_every      : {probe_every} steps  ({len(rows)} sondes effectuées)\n")
        f.write(f"  n_probe_batches  : {n_probe_batches} (fixes, moyennés)\n")
        f.write(f"  seed             : {seed}\n")
        f.write(f"  shared_params    : tous les params entraînables (décodeur + têtes)\n")
        f.write(f"  L_geo            : ConfLoss(StereoRegr3D_ScaleShiftInv(L21, avg_dis), alpha=0.2)\n")
        f.write(f"  L_cross          : CrossConsistencyLoss(use_sky_mask=True, stereo_only=True)\n")
        f.write(f"  alpha_star       : -<g_geo,g_cross> / ||g_cross||^2, clipped à [{ALPHA_STAR_MIN}, {ALPHA_STAR_MAX}]\n")
        f.write("=" * 120 + "\n\n")

        # ------------------------------------------------------------------
        # TABLEAU DES SONDES
        # ------------------------------------------------------------------
        header = (f"{'step':>6}  {'L_geo':>10}  {'L_cross':>10}  "
                  f"{'||g_geo||':>12}  {'||g_cross||':>12}  "
                  f"{'ratio_grad':>11}  {'<g_geo,g_cross>':>16}  {'cos_sim':>10}  "
                  f"{'a*_raw':>11}  {'a*_clip':>11}  {'||g_total||':>12}")
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for r in rows:
            f.write(f"{r['step']:>6d}  {r['L_geo']:>10.4f}  {r['L_cross']:>10.4f}  "
                    f"{r['norm_g_geo']:>12.4e}  {r['norm_g_cross']:>12.4e}  "
                    f"{r['ratio_grad']:>11.4f}  {r['dot']:>16.6e}  {r['cos_sim']:>+10.4f}  "
                    f"{r['alpha_star_raw']:>11.4f}  {r['alpha_star_clipped']:>11.4f}  "
                    f"{r['norm_g_total']:>12.4e}\n")

        # ------------------------------------------------------------------
        # RÉSUMÉ INITIAL / FINAL / RÉDUCTION
        # ------------------------------------------------------------------
        f.write("\n" + "=" * 120 + "\n")
        f.write("RÉSUMÉ INITIAL / FINAL / RÉDUCTION\n")
        f.write("=" * 120 + "\n")
        if rows:
            first = rows[0]
            last = rows[-1]
            f.write(f"{'métrique':>18}  {'initial':>16}  {'final':>16}  {'réduction':>12}\n")
            f.write("-" * 70 + "\n")
            for key in ['L_geo', 'L_cross', 'norm_g_geo', 'norm_g_cross',
                        'ratio_grad', 'dot', 'cos_sim',
                        'alpha_star_raw', 'alpha_star_clipped', 'norm_g_total']:
                v0 = first[key]
                v1 = last[key]
                if abs(v0) > 1e-12:
                    reduction = 100.0 * (1.0 - v1 / v0)
                    red_str = f"{reduction:>11.1f}%"
                else:
                    red_str = f"{'n/a':>12}"
                # format adapté
                if key.startswith('norm_g'):
                    f.write(f"{key:>18}  {v0:>16.4e}  {v1:>16.4e}  {red_str}\n")
                elif key in ('dot',):
                    f.write(f"{key:>18}  {v0:>16.4e}  {v1:>16.4e}  {red_str}\n")
                else:
                    f.write(f"{key:>18}  {v0:>16.6f}  {v1:>16.6f}  {red_str}\n")
            f.write(f"\n  Note : 'initial' = première sonde (step {first['step']}), "
                    f"'final' = dernière sonde (step {last['step']})\n")
        f.write("=" * 120 + "\n\n")

        # ------------------------------------------------------------------
        # RÉSUMÉ STATISTIQUE
        # ------------------------------------------------------------------
        f.write("=" * 120 + "\n")
        f.write("RÉSUMÉ STATISTIQUE\n")
        f.write("=" * 120 + "\n")

        for key, label in [
            ('ratio_grad',          'ratio_grad = ||g_geo|| / ||g_cross||'),
            ('cos_sim',             'cos_sim = <g_geo,g_cross> / (||g_geo||*||g_cross||)'),
            ('dot',                 '<g_geo, g_cross>'),
            ('alpha_star_raw',      'alpha_star_raw = -<g_geo,g_cross> / ||g_cross||^2'),
            ('alpha_star_clipped',  f'alpha_star_clipped (borné à [{ALPHA_STAR_MIN}, {ALPHA_STAR_MAX}])'),
            ('norm_g_total',        '||g_total|| = ||g_geo + alpha_star_clipped * g_cross||'),
        ]:
            vals = [r[key] for r in rows]
            f.write(f"\n  {label}\n")
            f.write(_fmt_stats(vals))

        # --- Stabilité des normes de gradient ---
        f.write("\n  Stabilité des normes de gradient (std sur les 5 batches)\n")
        std_geo = np.array([r['std_g_geo'] for r in rows])
        std_cross = np.array([r['std_g_cross'] for r in rows])
        mean_geo = np.array([r['norm_g_geo'] for r in rows])
        mean_cross = np.array([r['norm_g_cross'] for r in rows])
        f.write(f"    ||g_geo||   : CV moyen = {(std_geo / np.maximum(mean_geo, 1e-12)).mean():.3f}\n")
        f.write(f"    ||g_cross|| : CV moyen = {(std_cross / np.maximum(mean_cross, 1e-12)).mean():.3f}\n")

        # ------------------------------------------------------------------
        # HISTOGRAMME DE alpha_star_clipped
        # ------------------------------------------------------------------
        f.write("\n" + "=" * 120 + "\n")
        f.write("HISTOGRAMME DE alpha_star_clipped\n")
        f.write("=" * 120 + "\n")
        clipped = np.array([r['alpha_star_clipped'] for r in rows])
        bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        counts, _ = np.histogram(clipped, bins=bins)
        for i in range(len(bins) - 1):
            f.write(f"  [{bins[i]:.1f}, {bins[i+1]:.1f}] : {counts[i]:>3d} sondes\n")

        # --- Outliers de alpha_star_raw ---
        raw = np.array([r['alpha_star_raw'] for r in rows])
        n_below = int((raw < ALPHA_STAR_MIN).sum())
        n_above = int((raw > ALPHA_STAR_MAX).sum())
        f.write(f"\n  alpha_star_raw outliers :\n")
        f.write(f"    < {ALPHA_STAR_MIN} : {n_below} sondes\n")
        f.write(f"    > {ALPHA_STAR_MAX} : {n_above} sondes\n")
        f.write(f"    total sondes  : {len(raw)}\n")

        # ------------------------------------------------------------------
        # RECOMMANDATION
        # ------------------------------------------------------------------
        f.write("\n" + "=" * 120 + "\n")
        f.write("RECOMMANDATION\n")
        f.write("=" * 120 + "\n")
        median_ratio_grad = float(np.median([r['ratio_grad'] for r in rows]))
        median_alpha_raw = float(np.median([r['alpha_star_raw'] for r in rows]))
        median_alpha_clip = float(np.median([r['alpha_star_clipped'] for r in rows]))
        f.write(f"  alpha recommandé (ratio_grad médian)        : {median_ratio_grad:.4f}\n")
        f.write(f"  alpha recommandé (alpha_star_raw médian)    : {median_alpha_raw:.4f}\n")
        f.write(f"  alpha recommandé (alpha_star_clipped médian): {median_alpha_clip:.4f}\n")
        f.write("\n  Interprétation :\n")
        f.write("    - alpha_star minimise ||g_geo + alpha*g_cross||^2 (option 3).\n")
        f.write("    - Si alpha_star_raw < 0 : gradients alignés -> L_cross n'aide pas.\n")
        f.write("    - Si alpha_star_raw > 1 : gradients fortement opposés -> L_cross aide beaucoup.\n")
        f.write("    - Si alpha_star_clipped reste proche de 0 : L_cross est orthogonale à L_geo.\n")
        f.write("    - Comparer alpha_star_clipped à ratio_grad : les deux méthodes doivent converger.\n")


# ===========================================================================
# Main
# ===========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(DATASET_CONFIGS.keys()),
                        help='Un seul dataset (défaut: les 3)')
    parser.add_argument('--n_iters', type=int, default=N_ITERS,
                        help='Budget total de référence')
    parser.add_argument('--train_steps', type=int, default=TRAIN_STEPS,
                        help='Durée du run (alpha=0)')
    parser.add_argument('--probe_every', type=int, default=PROBE_EVERY,
                        help='Fréquence de sonde (en steps)')
    parser.add_argument('--n_probe_batches', type=int, default=N_PROBE_BATCHES)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--device', type=str, default=DEVICE)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    names = [args.dataset] if args.dataset else list(DATASET_CONFIGS.keys())
    for name in names:
        cls, kwargs = DATASET_CONFIGS[name]
        run_one_dataset(
            name, cls, kwargs,
            train_steps=args.train_steps,
            probe_every=args.probe_every,
            n_probe_batches=args.n_probe_batches,
            n_iters=args.n_iters,
            lr=args.lr, device=args.device, seed=args.seed,
            output_dir=args.output_dir,
        )


if __name__ == '__main__':
    main()
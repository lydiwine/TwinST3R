# tests/alpha_combined.py
"""
Run combiné : L_total = L_geo + alpha * L_cross
avec curriculum sur alpha :
    - steps [0, ALPHA_WARMUP_STEPS)              : alpha = 0
    - steps [warmup, warmup + ALPHA_RAMP_STEPS)  : ramp linéaire 0 -> ALPHA_MAX
    - steps [warmup + ramp, N_ITERS]             : alpha = ALPHA_MAX

Design (Option C) :
  - Entraînement PROPRE : 1 forward, 1 backward, 1 opt.step() par itération.
    Log console uniquement (pas de tableau step-par-step dans le fichier).
  - Sonde SÉPARÉE tous les PROBE_EVERY steps : mesure L_geo, L_cross, L_total,
    ||g_geo||, ||g_cross||, ||g_total||, ratio_grad sur N_PROBE_BATCHES
    batches fixes non vus. Aucune pollution de la trajectoire d'entraînement.

Sortie : un fichier texte par dataset dans OUTPUT_DIR, contenant :
  - En-tête (config)
  - Tableau des sondes (avec L_total et ||g_total||)
  - Résumé par phase
  - Question clé (variation de L_cross, L_geo, L_total avant/après activation)
  - Stabilité de ratio_grad après activation

Usage :
    python -m tests.alpha_combined
    python -m tests.alpha_combined --dataset Spring
    python -m tests.alpha_combined --alpha_max 0.5 --ramp_steps 200 --probe_every 25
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
# CONFIG -- toutes les variables clés, faciles à modifier
# ===========================================================================
# --- Curriculum sur alpha ---
ALPHA_MAX          = 0.8    # valeur cible de alpha
ALPHA_WARMUP_STEPS = 500    # steps avec alpha=0 avant le ramp
ALPHA_RAMP_STEPS   = 100    # durée du ramp linéaire (0 -> ALPHA_MAX)

# --- Run ---
N_ITERS            = 1500   # nombre total de steps d'entraînement
PROBE_EVERY        = 50     # fréquence de la sonde (en steps)

# --- Batches ---
N_TRAIN_BATCHES    = 2      # batches fixes pour l'entraînement
N_PROBE_BATCHES    = 5      # batches fixes pour la sonde (non vus)

# --- Optim ---
LR = 1e-4
SEED = 0
DEVICE = "cuda"
OUTPUT_DIR = "runs/alpha_combined"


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
    """Tous les params entraînables : décodeur + têtes."""
    return [p for p in model.parameters() if p.requires_grad]


def build_losses():
    L_geo = ConfLoss(StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis'), alpha=0.2)
    L_cross = CrossConsistencyLoss(use_sky_mask=True, stereo_only=True)
    return L_geo, L_cross


def _normalize_output(out):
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
# Curriculum sur alpha
# ===========================================================================
def get_alpha(step):
    """alpha(step) = 0 si step < warmup
                     ramp linéaire 0 -> ALPHA_MAX sur [warmup, warmup+ramp)
                     ALPHA_MAX au-delà."""
    if step < ALPHA_WARMUP_STEPS:
        return 0.0
    if step < ALPHA_WARMUP_STEPS + ALPHA_RAMP_STEPS:
        return ALPHA_MAX * (step - ALPHA_WARMUP_STEPS) / ALPHA_RAMP_STEPS
    return ALPHA_MAX


# ===========================================================================
# Step d'entraînement PROPRE (1 forward, 1 backward, 1 step)
# ===========================================================================
def train_step(model, view1, view2, L_geo_fn, L_cross_fn, alpha, opt):
    """Un seul forward, un seul backward, un seul opt.step().

    Retourne L_geo, L_cross, L_total (valeurs scalaires) -- déjà calculées
    dans le forward, donc gratuites à logger.
    """
    opt.zero_grad(set_to_none=True)
    pred1, pred2 = model(view1, view2)
    L_geo = _normalize_output(L_geo_fn(view1, view2, pred1, pred2))
    L_cross = _normalize_output(L_cross_fn(view1, view2, pred1, pred2))
    L_total = L_geo + alpha * L_cross
    L_total.backward()
    opt.step()
    return {
        'L_geo': L_geo.item(),
        'L_cross': L_cross.item(),
        'L_total': L_total.item(),
    }


# ===========================================================================
# Sonde de gradients (5 batches séparés, non vus)
# ===========================================================================
def probe_grad_norms(model, probe_batches, L_geo_fn, L_cross_fn, shared_params, seed, alpha):
    """Mesure L_geo, L_cross, L_total et ||g_geo||, ||g_cross||, ||g_total||
    sur les batches de sonde. Aucun opt.step() : les poids ne bougent pas.

    alpha est nécessaire pour calculer L_total = L_geo + alpha * L_cross
    et son gradient ||g_total||.

    Sauvegarde/restaure les running stats de BatchNorm pour ne pas polluer
    l'entraînement (on est en model.train()).
    """
    model.train()
    bn_state = save_bn_state(model)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    L_geo_vals, L_cross_vals, L_total_vals = [], [], []
    norm_g_geo_vals, norm_g_cross_vals, norm_g_total_vals = [], [], []

    for view1, view2 in probe_batches:
        # --- L_geo seule ---
        model.zero_grad(set_to_none=True)
        pred1, pred2 = model(view1, view2)
        L_geo = _normalize_output(L_geo_fn(view1, view2, pred1, pred2))
        g_geo = torch.autograd.grad(L_geo, shared_params, retain_graph=False, allow_unused=True)
        norm_geo = sum((g.norm() ** 2 for g in g_geo if g is not None),
                       torch.tensor(0.0, device=L_geo.device)) ** 0.5

        # --- L_cross seule ---
        model.zero_grad(set_to_none=True)
        pred1, pred2 = model(view1, view2)
        L_cross = _normalize_output(L_cross_fn(view1, view2, pred1, pred2))
        g_cross = torch.autograd.grad(L_cross, shared_params, retain_graph=False, allow_unused=True)
        norm_cross = sum((g.norm() ** 2 for g in g_cross if g is not None),
                         torch.tensor(0.0, device=L_cross.device)) ** 0.5

        # --- L_total = L_geo + alpha * L_cross ---
        model.zero_grad(set_to_none=True)
        pred1, pred2 = model(view1, view2)
        L_geo_3 = _normalize_output(L_geo_fn(view1, view2, pred1, pred2))
        L_cross_3 = _normalize_output(L_cross_fn(view1, view2, pred1, pred2))
        L_total = L_geo_3 + alpha * L_cross_3
        g_total = torch.autograd.grad(L_total, shared_params, retain_graph=False, allow_unused=True)
        norm_total = sum((g.norm() ** 2 for g in g_total if g is not None),
                         torch.tensor(0.0, device=L_total.device)) ** 0.5

        L_geo_vals.append(L_geo.item())
        L_cross_vals.append(L_cross.item())
        L_total_vals.append(L_total.item())
        norm_g_geo_vals.append(norm_geo.item())
        norm_g_cross_vals.append(norm_cross.item())
        norm_g_total_vals.append(norm_total.item())

    model.zero_grad(set_to_none=True)
    restore_bn_state(model, bn_state)

    L_geo_m = float(np.mean(L_geo_vals))
    L_cross_m = float(np.mean(L_cross_vals))
    L_total_m = float(np.mean(L_total_vals))
    norm_geo_m = float(np.mean(norm_g_geo_vals))
    norm_cross_m = float(np.mean(norm_g_cross_vals))
    norm_total_m = float(np.mean(norm_g_total_vals))

    return {
        'L_geo': L_geo_m,
        'L_cross': L_cross_m,
        'L_total': L_total_m,
        'norm_g_geo': norm_geo_m,
        'norm_g_cross': norm_cross_m,
        'norm_g_total': norm_total_m,
        'ratio_grad': norm_geo_m / max(norm_cross_m, 1e-12),
        'std_g_geo': float(np.std(norm_g_geo_vals)),
        'std_g_cross': float(np.std(norm_g_cross_vals)),
    }


# ===========================================================================
# Run complet
# ===========================================================================
def run_one_dataset(name, dataset_cls, dataset_kwargs,
                    n_iters=N_ITERS, probe_every=PROBE_EVERY,
                    n_probe_batches=N_PROBE_BATCHES, n_train_batches=N_TRAIN_BATCHES,
                    lr=LR, device=DEVICE, seed=SEED, output_dir=OUTPUT_DIR):
    print(f"\n{'=' * 100}")
    print(f"Dataset: {name}")
    print(f"  n_iters={n_iters}  alpha_max={ALPHA_MAX}  "
          f"warmup={ALPHA_WARMUP_STEPS}  ramp={ALPHA_RAMP_STEPS}  "
          f"probe_every={probe_every}")
    print(f"{'=' * 100}")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    # --- Dataset ---
    ds = dataset_cls(**dataset_kwargs)
    train_batch = [tuple(ds[i]) for i in range(n_train_batches)]
    view1_tr, view2_tr = todevice(default_collate(train_batch), device)

    probe_batch_raw = [tuple(ds[i]) for i in range(n_train_batches,
                                                    n_train_batches + n_probe_batches)]
    probe_batches = [todevice(default_collate([b]), device) for b in probe_batch_raw]

    # --- Modèle ---
    model = load_model(device)
    shared_params = get_shared_params(model)
    print(f"Shared params: {len(shared_params)} tensors, "
          f"{sum(p.numel() for p in shared_params):,} elements")

    L_geo_fn, L_cross_fn = build_losses()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    # --- Boucle ---
    step_rows = []    # valeurs L_geo, L_cross, L_total (pour debug console)
    probe_rows = []   # sondes complètes
    t0 = time.time()

    for step in range(n_iters + 1):
        alpha = get_alpha(step)

        # --- Sonde tous les probe_every steps ---
        if step % probe_every == 0:
            probe = probe_grad_norms(model, probe_batches, L_geo_fn, L_cross_fn,
                                     shared_params, seed=seed + step, alpha=alpha)
            probe['step'] = step
            probe['alpha'] = alpha
            probe_rows.append(probe)
            print(f"[probe {step:5d}] alpha={alpha:.3f}  "
                  f"L_geo={probe['L_geo']:.4f}  L_cross={probe['L_cross']:.4f}  "
                  f"L_total={probe['L_total']:.4f}  "
                  f"||g_geo||={probe['norm_g_geo']:.3e}  "
                  f"||g_cross||={probe['norm_g_cross']:.3e}  "
                  f"||g_total||={probe['norm_g_total']:.3e}  "
                  f"ratio={probe['ratio_grad']:.2f}")

        if step == n_iters:
            break

        # --- Step d'entraînement propre ---
        m = train_step(model, view1_tr, view2_tr, L_geo_fn, L_cross_fn, alpha, opt)
        m['step'] = step
        m['alpha'] = alpha
        step_rows.append(m)

        if step % 100 == 0:
            print(f"[step  {step:5d}] alpha={alpha:.3f}  "
                  f"L_geo={m['L_geo']:.4f}  L_cross={m['L_cross']:.4f}  "
                  f"L_total={m['L_total']:.4f}")

    elapsed = time.time() - t0
    print(f"Run terminé en {elapsed:.1f}s")

    # --- Écriture ---
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(output_dir, f"{name}_{ts}.txt")
    write_report(out_path, name, step_rows, probe_rows, n_iters, seed, probe_every)
    print(f"Rapport écrit : {out_path}")

    return step_rows, probe_rows


def write_report(path, dataset_name, step_rows, probe_rows, n_iters, seed, probe_every):
    """Écrit le rapport texte : en-tête + résumé global + tableau des sondes + résumés.

    Le tableau step-par-step n'est PAS écrit (seulement la sonde).
    """
    with open(path, 'w') as f:
        f.write("=" * 120 + "\n")
        f.write(f"Alpha combined -- Dataset: {dataset_name}\n")
        f.write("=" * 120 + "\n")
        f.write(f"  n_iters          : {n_iters}\n")
        f.write(f"  alpha_max        : {ALPHA_MAX}\n")
        f.write(f"  warmup           : {ALPHA_WARMUP_STEPS} steps\n")
        f.write(f"  ramp             : {ALPHA_RAMP_STEPS} steps\n")
        f.write(f"  probe_every      : {probe_every} steps ({len(probe_rows)} sondes)\n")
        f.write(f"  n_train_batches  : {N_TRAIN_BATCHES}\n")
        f.write(f"  n_probe_batches  : {N_PROBE_BATCHES}\n")
        f.write(f"  seed             : {seed}\n")
        f.write(f"  L_geo            : ConfLoss(StereoRegr3D_ScaleShiftInv(L21, avg_dis), alpha=0.2)\n")
        f.write(f"  L_cross          : CrossConsistencyLoss(use_sky_mask=True, stereo_only=True)\n")
        f.write("=" * 120 + "\n\n")

        # ------------------------------------------------------------------
        # RÉSUMÉ GLOBAL : initial / final / réduction
        # ------------------------------------------------------------------
        if probe_rows:
            first = probe_rows[0]
            last = probe_rows[-1]
            f.write("=" * 120 + "\n")
            f.write("RÉSUMÉ GLOBAL -- INITIAL / FINAL / RÉDUCTION\n")
            f.write("=" * 120 + "\n")
            f.write(f"{'métrique':>15}  {'initial':>14}  {'final':>14}  {'réduction':>12}\n")
            f.write("-" * 62 + "\n")
            for key in ['L_geo', 'L_cross', 'L_total',
                        'norm_g_geo', 'norm_g_cross', 'norm_g_total']:
                v0 = first[key]
                v1 = last[key]
                if abs(v0) > 1e-12:
                    reduction = 100.0 * (1.0 - v1 / v0)
                else:
                    reduction = float('nan')
                # Format adapté : notation scientifique pour les gradients, décimale pour les losses
                if key.startswith('norm_g'):
                    f.write(f"{key:>15}  {v0:>14.4e}  {v1:>14.4e}  {reduction:>11.1f}%\n")
                else:
                    f.write(f"{key:>15}  {v0:>14.4f}  {v1:>14.4f}  {reduction:>11.1f}%\n")
            f.write("\n  Note : 'initial' = première sonde (step %d), "
                    "'final' = dernière sonde (step %d)\n" % (first['step'], last['step']))
            f.write("=" * 120 + "\n\n")

        # ------------------------------------------------------------------
        # Tableau des sondes
        # ------------------------------------------------------------------
        f.write(f"TABLEAU -- SONDES ({N_PROBE_BATCHES} batches séparés, tous les {probe_every} steps)\n")
        f.write("-" * 120 + "\n")
        header = (f"{'step':>6}  {'alpha':>6}  "
                  f"{'L_geo':>10}  {'L_cross':>10}  {'L_total':>10}  "
                  f"{'||g_geo||':>12}  {'||g_cross||':>12}  {'||g_total||':>12}  "
                  f"{'ratio_grad':>11}")
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for r in probe_rows:
            f.write(f"{r['step']:>6d}  {r['alpha']:>6.3f}  "
                    f"{r['L_geo']:>10.4f}  {r['L_cross']:>10.4f}  {r['L_total']:>10.4f}  "
                    f"{r['norm_g_geo']:>12.4e}  {r['norm_g_cross']:>12.4e}  "
                    f"{r['norm_g_total']:>12.4e}  {r['ratio_grad']:>11.2f}\n")

        # ------------------------------------------------------------------
        # Résumé par phase
        # ------------------------------------------------------------------
        f.write("\n" + "=" * 120 + "\n")
        f.write("RÉSUMÉ PAR PHASE (sondes)\n")
        f.write("=" * 120 + "\n")

        pre  = [r for r in probe_rows if r['step'] < ALPHA_WARMUP_STEPS]
        mid  = [r for r in probe_rows
                if ALPHA_WARMUP_STEPS <= r['step'] < ALPHA_WARMUP_STEPS + ALPHA_RAMP_STEPS]
        post = [r for r in probe_rows
                if r['step'] >= ALPHA_WARMUP_STEPS + ALPHA_RAMP_STEPS]

        for label, rows in [("AVANT activation (alpha=0)", pre),
                             ("PENDANT le ramp", mid),
                             ("APRÈS activation (alpha=alpha_max)", post)]:
            if not rows:
                continue
            f.write(f"\n  {label}  ({len(rows)} sondes)\n")
            for key in ['L_geo', 'L_cross', 'L_total',
                        'norm_g_geo', 'norm_g_cross', 'norm_g_total', 'ratio_grad']:
                vals = np.array([r[key] for r in rows])
                f.write(f"    {key:15s} : moy={vals.mean():12.4e}  "
                        f"std={vals.std():12.4e}  "
                        f"min={vals.min():12.4e}  max={vals.max():12.4e}\n")

        # ------------------------------------------------------------------
        # Question clé
        # ------------------------------------------------------------------
        if pre and post:
            lcross_pre  = np.mean([r['L_cross'] for r in pre[-3:]])
            lcross_post = np.mean([r['L_cross'] for r in post[-3:]])
            lgeo_pre    = np.mean([r['L_geo']   for r in pre[-3:]])
            lgeo_post   = np.mean([r['L_geo']   for r in post[-3:]])
            ltot_pre    = np.mean([r['L_total'] for r in pre[-3:]])
            ltot_post   = np.mean([r['L_total'] for r in post[-3:]])
            gtot_pre    = np.mean([r['norm_g_total'] for r in pre[-3:]])
            gtot_post   = np.mean([r['norm_g_total'] for r in post[-3:]])

            f.write("\n" + "=" * 120 + "\n")
            f.write("QUESTION CLÉ (3 dernières sondes avant / après activation)\n")
            f.write("=" * 120 + "\n")
            f.write(f"  L_cross      : avant={lcross_pre:.4f}   après={lcross_post:.4f}   "
                    f"variation={100 * (lcross_post - lcross_pre) / max(abs(lcross_pre), 1e-8):+.1f}%\n")
            f.write(f"  L_geo        : avant={lgeo_pre:.4f}   après={lgeo_post:.4f}   "
                    f"variation={100 * (lgeo_post - lgeo_pre) / max(abs(lgeo_pre), 1e-8):+.1f}%\n")
            f.write(f"  L_total      : avant={ltot_pre:.4f}   après={ltot_post:.4f}   "
                    f"variation={100 * (ltot_post - ltot_pre) / max(abs(ltot_pre), 1e-8):+.1f}%\n")
            f.write(f"  ||g_total||  : avant={gtot_pre:.4e}   après={gtot_post:.4e}   "
                    f"variation={100 * (gtot_post - gtot_pre) / max(abs(gtot_pre), 1e-8):+.1f}%\n")
            f.write("\n  Interprétation :\n")
            f.write("    - Si L_cross diminue après activation -> losses compatibles, alpha viable.\n")
            f.write("    - Si L_cross stagne/explose -> losses en compétition, réduire alpha.\n")
            f.write("    - Si L_geo se dégrade -> alpha trop grand, L_cross écrase L_geo.\n")
            f.write("    - Si ||g_total|| explose après activation -> instabilité, réduire alpha ou lr.\n")

        # ------------------------------------------------------------------
        # Stabilité de ratio_grad après activation
        # ------------------------------------------------------------------
        post_probes = [r for r in probe_rows
                       if r['step'] >= ALPHA_WARMUP_STEPS + ALPHA_RAMP_STEPS]
        if post_probes:
            ratios = np.array([r['ratio_grad'] for r in post_probes])
            f.write("\n" + "=" * 120 + "\n")
            f.write("STABILITÉ DE ratio_grad APRÈS ACTIVATION (sondes)\n")
            f.write("=" * 120 + "\n")
            f.write(f"  nombre de sondes : {len(ratios)}\n")
            f.write(f"  médiane : {np.median(ratios):.4f}\n")
            f.write(f"  moyenne : {ratios.mean():.4f}\n")
            f.write(f"  std     : {ratios.std():.4f}\n")
            f.write(f"  min/max : {ratios.min():.4f} / {ratios.max():.4f}\n")


# ===========================================================================
# Main
# ===========================================================================
def main():
    global ALPHA_MAX, ALPHA_WARMUP_STEPS, ALPHA_RAMP_STEPS

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--n_iters', type=int, default=N_ITERS)
    parser.add_argument('--probe_every', type=int, default=PROBE_EVERY)
    parser.add_argument('--n_probe_batches', type=int, default=N_PROBE_BATCHES)
    parser.add_argument('--n_train_batches', type=int, default=N_TRAIN_BATCHES)
    parser.add_argument('--alpha_max', type=float, default=ALPHA_MAX)
    parser.add_argument('--warmup_steps', type=int, default=ALPHA_WARMUP_STEPS)
    parser.add_argument('--ramp_steps', type=int, default=ALPHA_RAMP_STEPS)
    parser.add_argument('--lr', type=float, default=LR)
    parser.add_argument('--device', type=str, default=DEVICE)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    ALPHA_MAX = args.alpha_max
    ALPHA_WARMUP_STEPS = args.warmup_steps
    ALPHA_RAMP_STEPS = args.ramp_steps

    names = [args.dataset] if args.dataset else list(DATASET_CONFIGS.keys())
    for name in names:
        cls, kwargs = DATASET_CONFIGS[name]
        run_one_dataset(
            name, cls, kwargs,
            n_iters=args.n_iters,
            probe_every=args.probe_every,
            n_probe_batches=args.n_probe_batches,
            n_train_batches=args.n_train_batches,
            lr=args.lr, device=args.device, seed=args.seed,
            output_dir=args.output_dir,
        )


if __name__ == '__main__':
    main()
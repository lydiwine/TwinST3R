# tests/loss_diagnostics.py
"""
Diagnostic des interactions entre L_geo et L_cross.

Expériences disponibles (--exp) :
  1. seeds        : rejouer les 3 configs (a=0, a=0.1, a=0.8) sur plusieurs seeds
  2. cross_norm   : comparer L_cross brut / sans confiance / normalisé par sum(C1*C2)
  3. detach_conf  : détacher les confiances dans L_cross (poids seulement)
  4. per_group    : tracer cos_sim et ratio par groupe de params et par step
  5. clip         : gradient clipping (Zhang 2020) pour séparer ||g|| de l'interaction

Fixes mémoire (v2) :
  - Fix 1 : torch.no_grad() dans les sondes + del explicites
  - Fix 2A : expandable_segments activé
  - Fix 3 : gc.collect() + empty_cache() entre les expériences

Usage :
    # Smoke test (rapide)
    python -m tests.loss_diagnostics --exp cross_norm --dataset Spring \
        --n_iters 10 --probe_every 5 --seeds 0

    # Run complet
    python -m tests.loss_diagnostics --exp all --dataset Spring
    python -m tests.loss_diagnostics --exp all

Sortie : un fichier texte par expérience dans runs/loss_diag/
"""
import argparse
import gc
import os
import time
from datetime import datetime
from collections import defaultdict

# --- Fix 2A : réduire la fragmentation mémoire AVANT tout import torch.cuda ---
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import numpy as np
import torch
from torch.utils.data import default_collate

from stereo import register
register()

from dust3r.losses import ConfLoss, L21
from stereo.losses import (
    StereoRegr3D_ScaleShiftInv,
    CrossConsistencyLoss,
)
from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
from dust3r.utils.device import todevice
from dust3r.model import AsymmetricCroCo3DStereo, inf


# ===========================================================================
# CONFIG
# ===========================================================================
N_ITERS         = 1500
PROBE_EVERY     = 50
N_TRAIN_BATCHES = 2
N_PROBE_BATCHES = 5

ALPHA_WARMUP    = 500
ALPHA_RAMP      = 100
ALPHA_LIST      = [0.0, 0.1, 0.8]
SEED_LIST       = [0, 1, 2, 3, 4]

CLIP_VALUES     = [None, 1.0, 0.1, 0.01]

LR = 1e-4
DEVICE = "cuda"
OUTPUT_DIR = "runs/loss_diag"

# --- Overrides runtime (mis à jour depuis la CLI dans main()) ---
_OVERRIDES = {
    'n_iters':      N_ITERS,
    'probe_every':  PROBE_EVERY,
    'alpha_list':   ALPHA_LIST,
    'seed_list':    SEED_LIST,
    'clip_values':  CLIP_VALUES,
    'alpha_warmup': ALPHA_WARMUP,
    'alpha_ramp':   ALPHA_RAMP,
}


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
    return [p for p in model.parameters() if p.requires_grad]


def get_param_groups(model):
    """Regroupe les paramètres en 3 groupes : decoder, heads, autres."""
    groups = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith('decoder') or name.startswith('dec_blocks'):
            groups['decoder'].append((name, p))
        elif name.startswith('downstream_head') or name.startswith('head'):
            groups['head'].append((name, p))
        else:
            groups['other'].append((name, p))
    return groups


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


def get_alpha(step, alpha_max):
    warmup = _OVERRIDES['alpha_warmup']
    ramp = _OVERRIDES['alpha_ramp']
    if step < warmup:
        return 0.0
    if step < warmup + ramp:
        return alpha_max * (step - warmup) / ramp
    return alpha_max


def free_memory():
    """Libère la mémoire Python + CUDA. À appeler entre les configs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def log_mem(tag=""):
    """Log l'usage mémoire CUDA actuel."""
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"    [mem {tag}] allocated={alloc:.2f}GB reserved={reserved:.2f}GB")


# ===========================================================================
# Statistiques de gradient
# ===========================================================================
def compute_grad_stats(g_geo, g_cross):
    dot = torch.tensor(0.0)
    norm_geo_sq = torch.tensor(0.0)
    norm_cross_sq = torch.tensor(0.0)
    for gg, gc in zip(g_geo, g_cross):
        if gg is not None:
            norm_geo_sq = norm_geo_sq + (gg ** 2).sum()
        if gc is not None:
            norm_cross_sq = norm_cross_sq + (gc ** 2).sum()
        if gg is not None and gc is not None:
            dot = dot + (gg * gc).sum()
    norm_geo = norm_geo_sq.sqrt()
    norm_cross = norm_cross_sq.sqrt()
    cos = dot / (norm_geo * norm_cross).clamp(min=1e-12)
    alpha_star = -dot / norm_cross_sq.clamp(min=1e-12)
    return {
        'dot': dot.item(),
        'norm_g_geo': norm_geo.item(),
        'norm_g_cross': norm_cross.item(),
        'cos_sim': cos.item(),
        'alpha_star_raw': alpha_star.item(),
        'alpha_star_clipped': float(np.clip(alpha_star.item(), 0.0, 1.0)),
    }


def probe_per_group(model, probe_batches, L_geo_fn, L_cross_fn, param_groups, seed):
    """Calcule cos_sim et ratio par groupe de params, moyennés sur les batches.

    Fix : un seul forward par batch, graphe retenu pour tous les groupes sauf le dernier.
    """
    model.train()
    bn_state = save_bn_state(model)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    acc = {gname: {'dot': [], 'ng': [], 'nc': []} for gname in param_groups}

    for view1, view2 in probe_batches:
        # --- Un seul forward : L_geo et L_cross partagent le graphe ---
        model.zero_grad(set_to_none=True)
        pred1, pred2 = model(view1, view2)
        L_geo = _normalize_output(L_geo_fn(view1, view2, pred1, pred2))
        L_cross = _normalize_output(L_cross_fn(view1, view2, pred1, pred2))

        # --- Somme scalaire : le graphe est unique et partagé ---
        L_sum = L_geo + L_cross   # astuce pour ne pas libérer le graphe entre les groupes

        groups = list(param_groups.items())
        for gi, (gname, plist) in enumerate(groups):
            params = [p for _, p in plist]
            is_last_group = (gi == len(groups) - 1)

            # On grad sur L_sum : le graphe est partagé, on peut le traverser plusieurs fois
            # en gardant retain_graph=True sauf au dernier appel
            retain = not is_last_group

            # Gradient de L_geo (via L_sum pour ne pas libérer)
            # NOTE : on grad directement L_geo + L_cross, puis on sépare
            # Approche alternative : deux appels avec retain_graph=True partout sauf dernier
            g_geo = torch.autograd.grad(
                L_geo, params,
                retain_graph=True,      # toujours retenir, on nettoiera après
                allow_unused=True,
            )
            g_cross = torch.autograd.grad(
                L_cross, params,
                retain_graph=retain,     # libère seulement au dernier groupe
                allow_unused=True,
            )

            dot = torch.tensor(0.0)
            ng_sq = torch.tensor(0.0)
            nc_sq = torch.tensor(0.0)
            for gg, gc in zip(g_geo, g_cross):
                if gg is not None:
                    ng_sq = ng_sq + (gg ** 2).sum()
                if gc is not None:
                    nc_sq = nc_sq + (gc ** 2).sum()
                if gg is not None and gc is not None:
                    dot = dot + (gg * gc).sum()
            acc[gname]['dot'].append(dot.item())
            acc[gname]['ng'].append(ng_sq.sqrt().item())
            acc[gname]['nc'].append(nc_sq.sqrt().item())

            del g_geo, g_cross

        # Libère tout
        del pred1, pred2, L_geo, L_cross, L_sum
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    restore_bn_state(model, bn_state)

    out = {}
    for gname, a in acc.items():
        dot = float(np.mean(a['dot']))
        ng = float(np.mean(a['ng']))
        nc = float(np.mean(a['nc']))
        out[gname] = {
            'dot': dot,
            'norm_g_geo': ng,
            'norm_g_cross': nc,
            'ratio': ng / max(nc, 1e-12),
            'cos_sim': dot / max(ng * nc, 1e-12),
        }
    return out


# ===========================================================================
# EXP 1 -- seeds
# ===========================================================================
def run_seeds(dataset_name, dataset_cls, dataset_kwargs, device):
    results = []
    for alpha in _OVERRIDES['alpha_list']:
        for seed in _OVERRIDES['seed_list']:
            row = run_one_combined(dataset_name, dataset_cls, dataset_kwargs,
                                   alpha, seed, device, tag='seeds')
            results.append({'alpha': alpha, 'seed': seed, **row})
            free_memory()
    return results


def run_one_combined(dataset_name, dataset_cls, dataset_kwargs,
                     alpha_max, seed, device, tag):
    n_iters = _OVERRIDES['n_iters']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    ds = dataset_cls(**dataset_kwargs)
    train_batch = [tuple(ds[i]) for i in range(N_TRAIN_BATCHES)]
    view1_tr, view2_tr = todevice(default_collate(train_batch), device)

    model = load_model(device)
    L_geo_fn, L_cross_fn = build_losses()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)

    L_geo_initial = None
    L_geo_final = None
    L_cross_initial = None
    L_cross_final = None

    for step in range(n_iters + 1):
        alpha = get_alpha(step, alpha_max)

        if step == 0:
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                p1, p2 = model(view1_tr, view2_tr)
                L_geo_initial = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2)).item()
                L_cross_initial = _normalize_output(L_cross_fn(view1_tr, view2_tr, p1, p2)).item()
            del p1, p2

        if step == n_iters:
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                p1, p2 = model(view1_tr, view2_tr)
                L_geo_final = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2)).item()
                L_cross_final = _normalize_output(L_cross_fn(view1_tr, view2_tr, p1, p2)).item()
            del p1, p2
            break

        opt.zero_grad(set_to_none=True)
        p1, p2 = model(view1_tr, view2_tr)
        L_geo = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2))
        L_cross = _normalize_output(L_cross_fn(view1_tr, view2_tr, p1, p2))
        L_total = L_geo + alpha * L_cross
        L_total.backward()
        opt.step()
        del p1, p2, L_geo, L_cross, L_total

    # Nettoyage fin de run
    del model, opt, view1_tr, view2_tr
    free_memory()

    return {
        'L_geo_init': L_geo_initial, 'L_geo_final': L_geo_final,
        'L_cross_init': L_cross_initial, 'L_cross_final': L_cross_final,
        'red_geo': 100 * (1 - L_geo_final / max(L_geo_initial, 1e-8)),
        'red_cross': 100 * (1 - L_cross_final / max(L_cross_initial, 1e-8)),
    }


# ===========================================================================
# EXP 2 -- cross_norm
# ===========================================================================
def cross_variants(gt1, gt2, pred1, pred2, use_sky_mask=True):
    """Calcule 3 variantes de L_cross.
    Fix 1 : appelée sous torch.no_grad() -> pas de graphe retenu.
    """
    from dust3r.inference import get_pred_pts3d
    from dust3r.utils.geometry import inv, geotrf
    from stereo.utils import compute_disparity_from_depth, warp_to_reference

    X1_pred = get_pred_pts3d(gt1, pred1, use_pose=False)
    X2_pred = get_pred_pts3d(gt2, pred2, use_pose=True)

    conf1 = pred1['conf']
    conf2 = pred2['conf']

    depth1 = geotrf(inv(gt1['camera_pose']), gt1['pts3d'])[..., 2]
    valid_depth1 = gt1['valid_mask']

    rel = inv(gt1['camera_pose']) @ gt2['camera_pose']
    baseline = rel[:, 0, 3]
    fx = gt1['camera_intrinsics'][:, 0, 0]

    disp = compute_disparity_from_depth(depth1, baseline, fx)
    X2_warped, in_bounds = warp_to_reference(X2_pred, disp)
    conf2_warped, _ = warp_to_reference(conf2.unsqueeze(-1), disp)
    conf2_warped = conf2_warped.squeeze(-1)

    valid = valid_depth1 & in_bounds
    if use_sky_mask:
        sky1 = gt1.get('sky_mask')
        if sky1 is not None:
            valid = valid & (~sky1.bool())

    dist = torch.norm(X1_pred - X2_warped, dim=-1)
    valid_f = valid.float()

    w = conf1 * conf2_warped
    denom_pix = valid_f.sum().clamp(min=1.0)
    L_raw = (w * dist * valid_f).sum() / denom_pix
    L_no_conf = (dist * valid_f).sum() / denom_pix
    w_valid = w * valid_f
    denom_w = w_valid.sum().clamp(min=1e-8)
    L_norm_sumw = (w * dist * valid_f).sum() / denom_w

    out = {
        'raw': L_raw.item(),
        'no_conf': L_no_conf.item(),
        'norm_sumw': L_norm_sumw.item(),
    }
    del X1_pred, X2_pred, X2_warped, conf2_warped, dist, w, valid_f
    return out


def run_cross_norm(dataset_name, dataset_cls, dataset_kwargs, device):
    rows = []
    n_iters = _OVERRIDES['n_iters']
    probe_every = _OVERRIDES['probe_every']
    for seed in _OVERRIDES['seed_list']:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        ds = dataset_cls(**dataset_kwargs)
        train_batch = [tuple(ds[i]) for i in range(N_TRAIN_BATCHES)]
        view1_tr, view2_tr = todevice(default_collate(train_batch), device)

        model = load_model(device)
        L_geo_fn, _ = build_losses()
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)

        for step in range(n_iters + 1):
            if step % probe_every == 0:
                # --- Sonde sous no_grad : pas de graphe retenu (Fix 1) ---
                model.eval()
                with torch.no_grad():
                    p1, p2 = model(view1_tr, view2_tr)
                    v = cross_variants(view1_tr, view2_tr, p1, p2)
                model.train()
                del p1, p2
                rows.append({'seed': seed, 'step': step, **v})
                torch.cuda.empty_cache()

            if step == n_iters:
                break
            opt.zero_grad(set_to_none=True)
            p1, p2 = model(view1_tr, view2_tr)
            L_geo = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2))
            L_geo.backward()
            opt.step()
            del p1, p2, L_geo

        del model, opt, view1_tr, view2_tr
        free_memory()
    return rows


# ===========================================================================
# EXP 3 -- detach_conf
# ===========================================================================
def _cross_variant_value(gt1, gt2, pred1, pred2, variant):
    """Retourne L_cross selon la variante. Appelée en graphe actif pendant train,
    sous no_grad pendant les mesures initiales/finales."""
    from dust3r.inference import get_pred_pts3d
    from dust3r.utils.geometry import inv, geotrf
    from stereo.utils import compute_disparity_from_depth, warp_to_reference

    X1_pred = get_pred_pts3d(gt1, pred1, use_pose=False)
    X2_pred = get_pred_pts3d(gt2, pred2, use_pose=True)

    conf1 = pred1['conf']
    conf2 = pred2['conf']

    if variant == 'detach':
        conf1 = conf1.detach()
        conf2 = conf2.detach()

    depth1 = geotrf(inv(gt1['camera_pose']), gt1['pts3d'])[..., 2]
    valid_depth1 = gt1['valid_mask']
    rel = inv(gt1['camera_pose']) @ gt2['camera_pose']
    baseline = rel[:, 0, 3]
    fx = gt1['camera_intrinsics'][:, 0, 0]
    disp = compute_disparity_from_depth(depth1, baseline, fx)

    X2_warped, in_bounds = warp_to_reference(X2_pred, disp)
    conf2_warped, _ = warp_to_reference(conf2.unsqueeze(-1), disp)
    conf2_warped = conf2_warped.squeeze(-1)

    valid = valid_depth1 & in_bounds
    sky1 = gt1.get('sky_mask')
    if sky1 is not None:
        valid = valid & (~sky1.bool())

    dist = torch.norm(X1_pred - X2_warped, dim=-1)
    valid_f = valid.float()
    w = conf1 * conf2_warped

    if variant == 'scaled':
        mean_w = (w * valid_f).sum() / valid_f.sum().clamp(min=1.0)
        w_norm = w / mean_w.clamp(min=1e-8)
        per_pixel = w_norm * dist * valid_f
        out = per_pixel.sum() / valid_f.sum().clamp(min=1.0)
    else:
        per_pixel = w * dist * valid_f
        out = per_pixel.sum() / valid_f.sum().clamp(min=1.0)

    del X1_pred, X2_pred, X2_warped, conf2_warped, dist, w, valid_f, per_pixel
    return out


def run_detach_conf(dataset_name, dataset_cls, dataset_kwargs, device):
    results = []
    for variant in ['baseline', 'detach', 'scaled']:
        for seed in _OVERRIDES['seed_list']:
            row = run_detach_variant(dataset_name, dataset_cls, dataset_kwargs,
                                     variant, seed, device)
            results.append({'variant': variant, 'seed': seed, **row})
            free_memory()
    return results


def run_detach_variant(dataset_name, dataset_cls, dataset_kwargs,
                       variant, seed, device):
    n_iters = _OVERRIDES['n_iters']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    ds = dataset_cls(**dataset_kwargs)
    train_batch = [tuple(ds[i]) for i in range(N_TRAIN_BATCHES)]
    view1_tr, view2_tr = todevice(default_collate(train_batch), device)

    model = load_model(device)
    L_geo_fn, _ = build_losses()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)

    alpha_max = 0.8
    L_geo_initial = None
    L_geo_final = None
    L_cross_final = None

    for step in range(n_iters + 1):
        alpha = get_alpha(step, alpha_max)

        if step == 0:
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                p1, p2 = model(view1_tr, view2_tr)
                L_geo_initial = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2)).item()
            del p1, p2

        if step == n_iters:
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                p1, p2 = model(view1_tr, view2_tr)
                L_geo_final = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2)).item()
                L_cross_final = _cross_variant_value(
                    view1_tr, view2_tr, p1, p2, variant).item()
            del p1, p2
            break

        # --- 1 SEUL forward pour l'entraînement (Fix 1) ---
        opt.zero_grad(set_to_none=True)
        p1, p2 = model(view1_tr, view2_tr)
        L_geo = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2))
        L_cross = _cross_variant_value(view1_tr, view2_tr, p1, p2, variant)
        L_total = L_geo + alpha * L_cross
        L_total.backward()
        opt.step()
        del p1, p2, L_geo, L_cross, L_total

    del model, opt, view1_tr, view2_tr
    free_memory()

    return {
        'L_geo_init': L_geo_initial,
        'L_geo_final': L_geo_final,
        'L_cross_final': L_cross_final,
        'red_geo': 100 * (1 - L_geo_final / max(L_geo_initial, 1e-8)),
    }


# ===========================================================================
# EXP 4 -- per_group
# ===========================================================================
def run_per_group(dataset_name, dataset_cls, dataset_kwargs, device):
    rows = []
    n_iters = _OVERRIDES['n_iters']
    probe_every = _OVERRIDES['probe_every']
    for seed in _OVERRIDES['seed_list']:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        ds = dataset_cls(**dataset_kwargs)
        train_batch = [tuple(ds[i]) for i in range(N_TRAIN_BATCHES)]
        view1_tr, view2_tr = todevice(default_collate(train_batch), device)

        probe_batch_raw = [tuple(ds[i]) for i in range(N_TRAIN_BATCHES,
                                                        N_TRAIN_BATCHES + N_PROBE_BATCHES)]
        probe_batches = [todevice(default_collate([b]), device) for b in probe_batch_raw]

        model = load_model(device)
        param_groups = get_param_groups(model)
        L_geo_fn, L_cross_fn = build_losses()
        opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)

        for step in range(n_iters + 1):
            if step % probe_every == 0:
                per_group = probe_per_group(model, probe_batches,
                                            L_geo_fn, L_cross_fn,
                                            param_groups, seed=seed + step)
                for gname, vals in per_group.items():
                    rows.append({'seed': seed, 'step': step,
                                 'group': gname, **vals})
                torch.cuda.empty_cache()

            if step == n_iters:
                break
            opt.zero_grad(set_to_none=True)
            p1, p2 = model(view1_tr, view2_tr)
            L_geo = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2))
            L_geo.backward()
            opt.step()
            del p1, p2, L_geo

        del model, opt, view1_tr, view2_tr, probe_batches
        free_memory()
    return rows


# ===========================================================================
# EXP 5 -- clip
# ===========================================================================
def run_clip(dataset_name, dataset_cls, dataset_kwargs, device):
    results = []
    for clip_val in _OVERRIDES['clip_values']:
        for seed in _OVERRIDES['seed_list']:
            row = run_clip_variant(dataset_name, dataset_cls, dataset_kwargs,
                                   clip_val, seed, device)
            results.append({'clip': clip_val, 'seed': seed, **row})
            free_memory()
    return results


def run_clip_variant(dataset_name, dataset_cls, dataset_kwargs,
                     clip_val, seed, device):
    n_iters = _OVERRIDES['n_iters']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    ds = dataset_cls(**dataset_kwargs)
    train_batch = [tuple(ds[i]) for i in range(N_TRAIN_BATCHES)]
    view1_tr, view2_tr = todevice(default_collate(train_batch), device)

    model = load_model(device)
    L_geo_fn, L_cross_fn = build_losses()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)

    alpha_max = 0.8
    L_geo_initial = None
    L_geo_final = None
    L_cross_final = None
    norms = []

    for step in range(n_iters + 1):
        alpha = get_alpha(step, alpha_max)

        if step == 0:
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                p1, p2 = model(view1_tr, view2_tr)
                L_geo_initial = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2)).item()
            del p1, p2

        if step == n_iters:
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                p1, p2 = model(view1_tr, view2_tr)
                L_geo_final = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2)).item()
                L_cross_final = _normalize_output(L_cross_fn(view1_tr, view2_tr, p1, p2)).item()
            del p1, p2
            break

        opt.zero_grad(set_to_none=True)
        p1, p2 = model(view1_tr, view2_tr)
        L_geo = _normalize_output(L_geo_fn(view1_tr, view2_tr, p1, p2))
        L_cross = _normalize_output(L_cross_fn(view1_tr, view2_tr, p1, p2))
        L_total = L_geo + alpha * L_cross
        L_total.backward()

        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_norm += (p.grad ** 2).sum().item()
        norms.append(total_norm ** 0.5)

        if clip_val is not None:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], clip_val)

        opt.step()
        del p1, p2, L_geo, L_cross, L_total

    tail_start = min(100, max(1, len(norms) // 4))
    del model, opt, view1_tr, view2_tr
    free_memory()

    return {
        'L_geo_init': L_geo_initial,
        'L_geo_final': L_geo_final,
        'L_cross_final': L_cross_final,
        'red_geo': 100 * (1 - L_geo_final / max(L_geo_initial, 1e-8)),
        'mean_norm': float(np.mean(norms[tail_start:])) if norms[tail_start:] else 0.0,
        'max_norm': float(np.max(norms[tail_start:])) if norms[tail_start:] else 0.0,
    }


# ===========================================================================
# Écriture des rapports
# ===========================================================================
def _safe_stats(vals, fmt=".2f"):
    if not vals:
        return "n/a"
    v = np.array(vals)
    return (f"mean={np.mean(v):{fmt}}  std={np.std(v):{fmt}}  "
            f"min={np.min(v):{fmt}}  max={np.max(v):{fmt}}")


def write_seeds_report(path, dataset_name, results):
    with open(path, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write(f"EXP 1 -- seeds -- Dataset: {dataset_name}\n")
        f.write("=" * 100 + "\n")
        f.write(f"  alphas: {_OVERRIDES['alpha_list']}\n")
        f.write(f"  seeds:  {_OVERRIDES['seed_list']}\n")
        f.write(f"  n_iters: {_OVERRIDES['n_iters']}\n\n")

        for alpha in _OVERRIDES['alpha_list']:
            rows = [r for r in results if r['alpha'] == alpha]
            red_geo = [r['red_geo'] for r in rows]
            red_cross = [r['red_cross'] for r in rows]
            f.write(f"alpha = {alpha}\n")
            f.write(f"  red_geo   : {_safe_stats(red_geo, '.2f')}\n")
            f.write(f"  red_cross : {_safe_stats(red_cross, '.2f')}\n\n")

        f.write("Détail :\n")
        f.write(f"{'alpha':>6}  {'seed':>4}  {'red_geo':>10}  {'red_cross':>10}\n")
        f.write("-" * 40 + "\n")
        for r in results:
            f.write(f"{r['alpha']:>6.2f}  {r['seed']:>4d}  {r['red_geo']:>10.2f}  {r['red_cross']:>10.2f}\n")


def write_cross_norm_report(path, dataset_name, results):
    with open(path, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write(f"EXP 2 -- cross_norm -- Dataset: {dataset_name}\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"{'seed':>4}  {'step':>6}  {'raw':>12}  {'no_conf':>12}  {'norm_sumw':>12}\n")
        f.write("-" * 55 + "\n")
        for r in results:
            f.write(f"{r['seed']:>4d}  {r['step']:>6d}  {r['raw']:>12.6f}  "
                    f"{r['no_conf']:>12.6f}  {r['norm_sumw']:>12.6f}\n")

        f.write("\nRésumé par seed (10 dernières sondes) :\n")
        for seed in sorted(set(r['seed'] for r in results)):
            rows = [r for r in results if r['seed'] == seed]
            last = rows[-10:] if len(rows) >= 10 else rows
            f.write(f"  seed {seed} : raw={np.mean([r['raw'] for r in last]):.6f}  "
                    f"no_conf={np.mean([r['no_conf'] for r in last]):.6f}  "
                    f"norm_sumw={np.mean([r['norm_sumw'] for r in last]):.6f}\n")


def write_detach_conf_report(path, dataset_name, results):
    with open(path, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write(f"EXP 3 -- detach_conf -- Dataset: {dataset_name}\n")
        f.write("=" * 100 + "\n\n")
        for variant in ['baseline', 'detach', 'scaled']:
            rows = [r for r in results if r['variant'] == variant]
            red_geo = [r['red_geo'] for r in rows]
            lcross_f = [r['L_cross_final'] for r in rows]
            f.write(f"variant = {variant}\n")
            f.write(f"  red_geo     : {_safe_stats(red_geo, '.2f')}\n")
            f.write(f"  L_cross_fin : {_safe_stats(lcross_f, '.6f')}\n\n")

        f.write("Détail :\n")
        f.write(f"{'variant':>10}  {'seed':>4}  {'red_geo':>10}  {'L_cross_final':>15}\n")
        f.write("-" * 50 + "\n")
        for r in results:
            f.write(f"{r['variant']:>10}  {r['seed']:>4d}  {r['red_geo']:>10.2f}  "
                    f"{r['L_cross_final']:>15.6f}\n")


def write_per_group_report(path, dataset_name, results):
    with open(path, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write(f"EXP 4 -- per_group -- Dataset: {dataset_name}\n")
        f.write("=" * 100 + "\n\n")
        f.write(f"{'seed':>4}  {'step':>6}  {'group':>10}  "
                f"{'||g_geo||':>12}  {'||g_cross||':>12}  {'ratio':>10}  {'cos_sim':>10}\n")
        f.write("-" * 85 + "\n")
        for r in results:
            f.write(f"{r['seed']:>4d}  {r['step']:>6d}  {r['group']:>10}  "
                    f"{r['norm_g_geo']:>12.4e}  {r['norm_g_cross']:>12.4e}  "
                    f"{r['ratio']:>10.4f}  {r['cos_sim']:>+10.4f}\n")


def write_clip_report(path, dataset_name, results):
    with open(path, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write(f"EXP 5 -- clip -- Dataset: {dataset_name}\n")
        f.write("=" * 100 + "\n\n")
        for clip_val in _OVERRIDES['clip_values']:
            rows = [r for r in results if r['clip'] == clip_val]
            red_geo = [r['red_geo'] for r in rows]
            mean_norm = [r['mean_norm'] for r in rows]
            f.write(f"clip = {clip_val}\n")
            f.write(f"  red_geo   : {_safe_stats(red_geo, '.2f')}\n")
            f.write(f"  ||g|| moy : {_safe_stats(mean_norm, '.4e')}\n\n")

        f.write("Détail :\n")
        f.write(f"{'clip':>8}  {'seed':>4}  {'red_geo':>10}  {'mean_norm':>12}  {'max_norm':>12}\n")
        f.write("-" * 55 + "\n")
        for r in results:
            clip_str = 'None' if r['clip'] is None else f"{r['clip']:.3f}"
            f.write(f"{clip_str:>8}  {r['seed']:>4d}  {r['red_geo']:>10.2f}  "
                    f"{r['mean_norm']:>12.4e}  {r['max_norm']:>12.4e}\n")


# ===========================================================================
# Main
# ===========================================================================
EXPERIMENTS = {
    'seeds':       (run_seeds,       write_seeds_report),
    'cross_norm':  (run_cross_norm,  write_cross_norm_report),
    'detach_conf': (run_detach_conf, write_detach_conf_report),
    'per_group':   (run_per_group,   write_per_group_report),
    'clip':        (run_clip,        write_clip_report),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', type=str, default='all',
                        choices=list(EXPERIMENTS.keys()) + ['all'])
    parser.add_argument('--dataset', type=str, default=None,
                        choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument('--device', type=str, default=DEVICE)
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    # --- Overrides CLI ---
    parser.add_argument('--n_iters', type=int, default=N_ITERS)
    parser.add_argument('--probe_every', type=int, default=PROBE_EVERY)
    parser.add_argument('--alphas', type=str, default=None,
                        help='Liste d\'alphas séparés par virgule (ex: 0.0,0.8)')
    parser.add_argument('--seeds', type=str, default=None,
                        help='Liste de seeds séparés par virgule (ex: 0,1)')
    parser.add_argument('--clips', type=str, default=None,
                        help='Liste de clips (ex: none,1.0,0.1)')
    args = parser.parse_args()

    # --- Application des overrides ---
    _OVERRIDES['n_iters'] = args.n_iters
    _OVERRIDES['probe_every'] = args.probe_every
    if args.alphas is not None:
        _OVERRIDES['alpha_list'] = [float(a) for a in args.alphas.split(',')]
    if args.seeds is not None:
        _OVERRIDES['seed_list'] = [int(s) for s in args.seeds.split(',')]
    if args.clips is not None:
        _OVERRIDES['clip_values'] = [
            None if c.strip().lower() == 'none' else float(c)
            for c in args.clips.split(',')
        ]

    # Adapte warmup/ramp si n_iters est petit
    if args.n_iters < 500:
        _OVERRIDES['alpha_warmup'] = max(1, args.n_iters // 3)
        _OVERRIDES['alpha_ramp'] = max(1, args.n_iters // 10)
        print(f"[override] warmup={_OVERRIDES['alpha_warmup']}  ramp={_OVERRIDES['alpha_ramp']}")

    print(f"\n[config] PYTORCH_CUDA_ALLOC_CONF={os.environ.get('PYTORCH_CUDA_ALLOC_CONF')}")

    exps = list(EXPERIMENTS.keys()) if args.exp == 'all' else [args.exp]
    datasets = [args.dataset] if args.dataset else list(DATASET_CONFIGS.keys())

    os.makedirs(args.output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for exp_name in exps:
        run_fn, write_fn = EXPERIMENTS[exp_name]
        for ds_name in datasets:
            ds_cls, ds_kwargs = DATASET_CONFIGS[ds_name]
            print(f"\n{'=' * 100}")
            print(f"EXP {exp_name} | Dataset {ds_name} | n_iters={_OVERRIDES['n_iters']}")
            print(f"{'=' * 100}")
            log_mem("before")
            t0 = time.time()
            results = run_fn(ds_name, ds_cls, ds_kwargs, args.device)
            elapsed = time.time() - t0
            log_mem("after")
            print(f"Terminé en {elapsed:.1f}s")

            out_path = os.path.join(args.output_dir,
                                    f"{exp_name}_{ds_name}_{ts}.txt")
            write_fn(out_path, ds_name, results)
            print(f"Rapport écrit : {out_path}")

            # --- Fix 3 : libération entre les expériences ---
            free_memory()


if __name__ == '__main__':
    main()
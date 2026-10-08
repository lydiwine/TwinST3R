# tests/test_ablation_dry_run.py
"""
Dry-run des 4 configurations d'ablation :
    1. cross_sky_on   : L_cross_consistency seule, sky mask ON
    2. cross_sky_off  : L_cross_consistency seule, sky mask OFF
    3. geo_sky_on     : L_geo_stereo seule (sky mask toujours ON)
    4. curriculum     : testé dans ses deux phases (avant / après le switch)

Pour chaque phase : modèle neuf (seed fixe), 1 itération forward + backward + step
sur un batch réel de N_PAIRS paires Spring (quick=True), puis log du dict `details`.

Vérifications automatiques (assert) :
    - loss et gradients finis
    - les clés de `details` d'une config = exactement l'union des clés de ses
      composantes actives. Les clés de référence de chaque composante sont celles
      observées dans les configs mono-composante (geo_sky_on pour geo,
      cross_sky_on pour cross).
    - les clés geo et cross sont disjointes (MultiLoss.forward fait `details |= details2` :
      une collision écraserait une valeur sans erreur).
    - curriculum avant switch = clés geo ; après switch = clés geo + cross.
    - cross_sky_off : clés disjointes de geo ; l'égalité avec cross_sky_on est
      seulement affichée (elle dépend de ce que CrossConsistencyLoss.get_name /
      compute_loss encode pour le flag sky mask).
"""
import argparse
import numpy as np
import torch
from stereo import register
register()

from stereo.ablation import build_criterion, build_curriculum_criterion
from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from dust3r.utils.device import todevice
from torch.utils.data import default_collate
from dust3r.model import AsymmetricCroCo3DStereo, inf

MODEL_STR = ("AsymmetricCroCo3DStereo(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', "
             "img_size=(512, 512), head_type='dpt', output_mode='pts3d', depth_mode=('exp', -inf, inf), conf_mode=('exp', 1, inf), "
             "enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, dec_embed_dim=768, dec_depth=12, dec_num_heads=12, freeze='encoder')")

SEED = 0
N_PAIRS = 2
LR = 1e-4
DEVICE = 'cuda'

# Valeurs de test du curriculum et de alpha (unité de `progress` : arbitraire, cf. ablation.py)
ALPHA = 0.1
SWITCH_AT = 1
SPRING_KWARGS = dict(dataset_location='data/spring', quick=True,
                     resolution=(512, 288), aug_crop=16, z_far=80)

# (label de la phase, factory du critère, composantes attendues)
PHASES = [
    ("cross_sky_on",
     lambda: build_criterion(False, True, True, ALPHA), {"cross"}),
    ("cross_sky_off",
     lambda: build_criterion(False, True, False, ALPHA), {"cross"}),
    ("geo_sky_on",
     lambda: build_criterion(True, False), {"geo"}),
    ("curriculum[avant switch]",
     lambda: build_curriculum_criterion(SWITCH_AT - 1, SWITCH_AT, True, ALPHA), {"geo"}),
    ("curriculum[apres switch]",
     lambda: build_curriculum_criterion(SWITCH_AT, SWITCH_AT, True, ALPHA), {"geo", "cross"}),
]


def load_model(args, device):
    model = eval(args.model).to(device)
    if args.pretrained and not args.resume:
        ckpt = torch.load(args.pretrained, map_location=device)
        model.load_state_dict(ckpt['model'], strict=False)
        del ckpt
    return model


def make_model():
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); np.random.seed(SEED)
    args = argparse.Namespace(model=MODEL_STR, pretrained=None, resume=False)
    model = load_model(args, DEVICE)
    for p in model.parameters():
        p.requires_grad_(True)
    model.train()
    return model


def _scalarize(label, key, value):
    """float(value) si scalaire. Sinon (tenseur non scalaire dans `details`) : moyenne,
    avec un WARN qui nomme la clé fautive (ces valeurs peuvent casser un logger
    qui appelle .item() / float() sur chaque entrée de details)."""
    try:
        return float(value)
    except (TypeError, ValueError):
        arr = torch.as_tensor(value).detach().float()
        print(f"[WARN] [{label}] details['{key}'] non scalaire "
              f"(type={type(value).__name__}, shape={tuple(arr.shape)}) : moyenne enregistrée")
        return float(arr.mean())


def run_phase(label, factory, cpu_batch):
    criterion = factory()
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    view1, view2 = todevice(cpu_batch, DEVICE)

    opt.zero_grad()
    pred1, pred2 = model(view1, view2)
    loss, details = criterion(view1, view2, pred1, pred2)
    assert torch.isfinite(loss).all(), f"[{label}] loss non finie : {loss}"
    loss.backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"[{label}] gradient non fini dans {n}"
    opt.step()

    out = {k: _scalarize(label, k, v) for k, v in details.items()}
    loss_value = float(loss)
    del model, opt, criterion, pred1, pred2, loss
    torch.cuda.empty_cache()
    return loss_value, out


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    ds = StereoSpringDUSt3R(**SPRING_KWARGS)
    pairs = [tuple(ds[i]) for i in range(min(N_PAIRS, len(ds)))]
    cpu_batch = default_collate(pairs)
    for i, name in enumerate(("view1", "view2")):
        sm = cpu_batch[i].get('sky_mask')
        vm = cpu_batch[i].get('valid_mask')
        if sm is None:
            print(f"sky_mask {name} : absent")
        else:
            print(f"sky_mask {name} : {float(sm.float().mean()):.4%} des pixels")
            if vm is not None and sm.shape == vm.shape:
                both = float((sm.bool() & vm.bool()).float().mean())
                print(f"  pixels valid_mask ET sky_mask ({name}) : {both:.4%}"
                      + ("   <- sky mask sans effet possible sur ce batch" if both == 0 else ""))

    losses, details = {}, {}
    for label, factory, _ in PHASES:
        print(f"\n--- {label} ---")
        losses[label], details[label] = run_phase(label, factory, cpu_batch)
        print(f"loss={losses[label]:.4f}  clés={sorted(details[label])}")

    # ---- vérifications ----
    k_geo = set(details["geo_sky_on"])
    k_cross = set(details["cross_sky_on"])
    assert k_geo, "geo_sky_on : details vide"
    assert k_cross, "cross_sky_on : details vide"
    collision = k_geo & k_cross
    assert not collision, (f"clés communes entre geo et cross (écrasement silencieux "
                           f"dans MultiLoss.forward) : {sorted(collision)}")

    expected = {"geo": k_geo, "cross": k_cross}
    for label, _, comps in PHASES:
        got = set(details[label])
        if label == "cross_sky_off":
            assert not (got & k_geo), f"[{label}] clés geo présentes : {sorted(got & k_geo)}"
            assert got, f"[{label}] details vide"
            same = "identiques" if got == k_cross else "DIFFERENTES"
            print(f"\n[INFO] clés cross sky ON vs OFF : {same}")
            if got != k_cross:
                print(f"       seulement ON  : {sorted(k_cross - got)}")
                print(f"       seulement OFF : {sorted(got - k_cross)}")
            continue
        want = set().union(*(expected[c] for c in comps))
        assert got == want, (f"[{label}] clés inattendues.\n  attendues : {sorted(want)}\n"
                             f"  obtenues  : {sorted(got)}\n  en trop   : {sorted(got - want)}\n"
                             f"  manquantes: {sorted(want - got)}")

    if abs(losses["cross_sky_on"] - losses["cross_sky_off"]) < 1e-9:
        print("\n[WARN] cross_sky_on et cross_sky_off donnent exactement la même loss : "
              "le flag n'a aucun effet observable sur ce batch.")

    # ---- tableau récapitulatif ----
    print("\n" + "=" * 100)
    print("Récapitulatif : config -> clés loggées -> valeurs")
    print("=" * 100)
    for label, _, comps in PHASES:
        print(f"\n{label}  (composantes : {sorted(comps)}, loss={losses[label]:.4f})")
        for k in sorted(details[label]):
            print(f"    {k:60s} {details[label][k]:.6f}")
    print("\nOK : toutes les vérifications passent.")


if __name__ == '__main__':
    main()
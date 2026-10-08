# tests/info.py
"""
Découvre d'abord OÙ sont définies les classes, puis les importe dynamiquement.
Recherche limitée à stereo/ et tests/ pour use_sky_mask.

Usage :
    cd ~/Monst3r/monst3r
    python -m tests.info
"""
import os
import sys
import re
import importlib
import subprocess
import traceback

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SEP = "=" * 78
def hdr(s):
    print("\n" + SEP)
    print(s)
    print(SEP)


def grep(pattern, paths=('.',), flags='-rn'):
    r = subprocess.run(['grep', flags, pattern] + list(paths),
                       capture_output=True, text=True, cwd=ROOT)
    return r.stdout.strip()


# =====================================================================
# 0) DÉCOUVRIR OÙ SONT DÉFINIES LES CLASSES
# =====================================================================
hdr("0) DÉCOUVERTE — OÙ SONT DÉFINIES LES CLASSES ?")

CLASSES = [
    'ConfLoss',
    'MultiLoss',
    'Regr3D',
    'Regr3D_ShiftInv',
    'Regr3D_ScaleInv',
    'Regr3D_ScaleShiftInv',
    'StereoMetricMixin',
    'StereoRegr3D',
    'StereoRegr3D_ShiftInv',
    'StereoRegr3D_ScaleInv',
    'StereoRegr3D_ScaleShiftInv',
    'CrossConsistencyLoss',
]

# Pour chaque classe, trouver le fichier où elle est définie
class_locations = {}
for cls in CLASSES:
    out = grep(rf'^class {cls}\b')
    if out:
        # On prend la première occurrence
        first = out.splitlines()[0]
        path = first.split(':')[0].lstrip('./')
        class_locations[cls] = path
        print(f"  {cls:32s} -> {path}")
    else:
        class_locations[cls] = None
        print(f"  {cls:32s} -> [!] introuvable")

# Contenu réel de stereo/losses.py pour comprendre ce qu'il contient
print("\n--- Contenu (noms de classes/défs) de stereo/losses.py ---")
out = grep(r'^(class|def) ', ['stereo/losses.py'])
print(out if out else "  [!] vide ou inexistant.")


# =====================================================================
# 1) get_name() — SOURCES + EXÉCUTION
# =====================================================================
hdr("1) get_name() — SOURCES + EXÉCUTION")

import inspect

# --- Sources statiques (via inspect sur les classes trouvées) ---
def source_of_get_name(cls):
    try:
        return inspect.getsource(cls.get_name)
    except Exception as e:
        return f"[!] {e}"

# Import dynamique des classes depuis leur module réel
def import_class(cls_name):
    path = class_locations.get(cls_name)
    if not path:
        return None
    # path = 'stereo/losses.py' -> module = 'stereo.losses'
    mod_path = path[:-3].replace('/', '.')
    try:
        mod = importlib.import_module(mod_path)
        return getattr(mod, cls_name, None)
    except Exception as e:
        print(f"  [!] import {mod_path}.{cls_name} : {e}")
        return None

for cls_name in ('Regr3D', 'StereoRegr3D_ScaleShiftInv', 'CrossConsistencyLoss'):
    cls = import_class(cls_name)
    if cls is None:
        continue
    print(f"\n--- {cls_name}.get_name (source) ---")
    print(source_of_get_name(cls))

# --- Exécution réelle ---
print("\n--- get_name() exécuté sur instances réelles ---")

try:
    import torch
    from dust3r.losses import ConfLoss, L21

    Regr3D = import_class('Regr3D')
    SR3D_SSI = import_class('StereoRegr3D_ScaleShiftInv')
    SR3D = import_class('StereoRegr3D')
    SR3D_SI = import_class('StereoRegr3D_ShiftInv')
    SR3D_ScI = import_class('StereoRegr3D_ScaleInv')
    CCL = import_class('CrossConsistencyLoss')

    to_try = [
        ("Regr3D(L21, avg_dis)",
            lambda: Regr3D(L21, norm_mode='avg_dis') if Regr3D else None),
        ("StereoRegr3D(L21, avg_dis)",
            lambda: SR3D(L21, norm_mode='avg_dis') if SR3D else None),
        ("StereoRegr3D_ShiftInv(L21, avg_dis)",
            lambda: SR3D_SI(L21, norm_mode='avg_dis') if SR3D_SI else None),
        ("StereoRegr3D_ScaleInv(L21, avg_dis)",
            lambda: SR3D_ScI(L21, norm_mode='avg_dis') if SR3D_ScI else None),
        ("StereoRegr3D_ScaleShiftInv(L21, avg_dis)",
            lambda: SR3D_SSI(L21, norm_mode='avg_dis') if SR3D_SSI else None),
        ("CrossConsistencyLoss(True)",
            lambda: CCL(use_sky_mask=True) if CCL else None),
        ("CrossConsistencyLoss(False)",
            lambda: CCL(use_sky_mask=False) if CCL else None),
    ]

    for label, make in to_try:
        try:
            obj = make()
            if obj is None:
                print(f"  {label:42s} -> [skip] classe non importée")
                continue
            print(f"  {label:42s} -> {obj.get_name()!r}")
        except Exception as e:
            print(f"  {label:42s} -> ERREUR: {type(e).__name__}: {e}")

    # ConfLoss enveloppe
    if SR3D_SSI:
        try:
            cl = ConfLoss(SR3D_SSI(L21, norm_mode='avg_dis'), alpha=0.2)
            print(f"  ConfLoss(StereoRegr3D_ScaleShiftInv)        -> {cl.get_name()!r}")
        except Exception as e:
            print(f"  ConfLoss(...) -> ERREUR: {e}")

except Exception:
    traceback.print_exc()


# =====================================================================
# 2) dict `details` — forward réel
# =====================================================================
hdr("2) dict `details` — CLÉS RÉELLES")

try:
    import torch

    B, H, W = 1, 32, 32
    def mk_view():
        return {
            'img': torch.randn(B, 3, H, W),
            'pts3d': torch.randn(B, H, W, 3),
            'valid_mask': torch.ones(B, H, W, dtype=torch.bool),
            'camera_pose': torch.eye(4).unsqueeze(0).repeat(B, 1, 1),
            'camera_intrinsics': torch.eye(3).unsqueeze(0).repeat(B, 1, 1),
            'is_stereo': torch.ones(B, dtype=torch.bool),
        }
    v1, v2 = mk_view(), mk_view()
    p1 = {'pts3d': torch.randn(B, H, W, 3), 'conf': torch.rand(B, H, W)}
    p2 = {'pts3d': torch.randn(B, H, W, 3), 'conf': torch.rand(B, H, W)}

    def try_forward(label, criterion):
        print(f"\n--- {label} ---")
        if criterion is None:
            print("  [skip]")
            return
        try:
            ret = criterion(v1, v2, p1, p2)
            print(f"  type(ret) = {type(ret).__name__}")
            if isinstance(ret, tuple):
                print(f"  len(ret) = {len(ret)}")
                details = ret[1] if len(ret) > 1 else None
                if isinstance(details, dict):
                    print(f"  details keys = {sorted(details.keys())}")
                    for k, v in details.items():
                        print(f"    {k!r} = {v}")
                else:
                    print(f"  details = {details!r}")
            else:
                print(f"  ret = {ret!r}")
        except Exception as e:
            print(f"  [!] {type(e).__name__}: {e}")

    from dust3r.losses import ConfLoss, L21
    Regr3D = import_class('Regr3D')
    SR3D_SSI = import_class('StereoRegr3D_ScaleShiftInv')
    CCL = import_class('CrossConsistencyLoss')

    try_forward("ConfLoss(StereoRegr3D_ScaleShiftInv(L21, avg_dis))",
                ConfLoss(SR3D_SSI(L21, norm_mode='avg_dis'), alpha=0.2)
                if SR3D_SSI else None)
    try_forward("StereoRegr3D_ScaleShiftInv(L21, avg_dis)",
                SR3D_SSI(L21, norm_mode='avg_dis') if SR3D_SSI else None)
    try_forward("CrossConsistencyLoss(use_sky_mask=True)",
                CCL(use_sky_mask=True, stereo_only=True) if CCL else None)
    try_forward("CrossConsistencyLoss(use_sky_mask=False)",
                CCL(use_sky_mask=False, stereo_only=True) if CCL else None)

except Exception:
    traceback.print_exc()


# =====================================================================
# 3) use_sky_mask — occurrences dans stereo/ et tests/ UNIQUEMENT
# =====================================================================
hdr("3) use_sky_mask — OCCURRENCES DANS stereo/ ET tests/")

paths = [p for p in ('stereo', 'tests') if os.path.isdir(os.path.join(ROOT, p))]
print(f"[*] Dossiers scannés : {paths}")
out = grep(r'use_sky_mask', paths)
print(out if out else "[-] introuvable dans ces dossiers.")


# =====================================================================
# 4) get_all_pts3d — source + retour réel
# =====================================================================
hdr("4) get_all_pts3d — SOURCE + RETOUR RÉEL")

SMM = import_class('StereoMetricMixin')
if SMM is None:
    print("[!] StereoMetricMixin non importable.")
else:
    try:
        print("--- Signature inspect ---")
        print(f"  {inspect.signature(SMM.get_all_pts3d)}")
        print("\n--- Source complète ---")
        print(inspect.getsource(SMM.get_all_pts3d))
    except Exception as e:
        print(f"[!] {e}")

    # Retour réel
    print("\n--- Retour réel sur mini-batch factice ---")
    try:
        import torch
        B, H, W = 1, 16, 16
        def mk_view():
            return {
                'img': torch.randn(B, 3, H, W),
                'pts3d': torch.randn(B, H, W, 3),
                'valid_mask': torch.ones(B, H, W, dtype=torch.bool),
                'camera_pose': torch.eye(4).unsqueeze(0).repeat(B, 1, 1),
                'camera_intrinsics': torch.eye(3).unsqueeze(0).repeat(B, 1, 1),
                'is_stereo': torch.ones(B, dtype=torch.bool),
            }
        v1, v2 = mk_view(), mk_view()
        p1 = {'pts3d': torch.randn(B, H, W, 3), 'conf': torch.rand(B, H, W)}
        p2 = {'pts3d': torch.randn(B, H, W, 3), 'conf': torch.rand(B, H, W)}

        SR3D_SSI = import_class('StereoRegr3D_ScaleShiftInv')
        from dust3r.losses import L21
        crit = SR3D_SSI(L21, norm_mode='avg_dis')
        out = crit.get_all_pts3d(v1, v2, p1, p2)
        print(f"  type(out) = {type(out).__name__}")
        if isinstance(out, tuple):
            print(f"  len(out) = {len(out)}")
            for i, o in enumerate(out):
                t = type(o).__name__
                if hasattr(o, 'shape'):
                    t += f" shape={tuple(o.shape)}"
                print(f"    [{i}] {t}")
    except Exception as e:
        print(f"  [!] {type(e).__name__}: {e}")


hdr("FIN")
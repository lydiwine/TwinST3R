# tests/test_reprojection.py
"""Test de reprojection en boucle fermée pour les datasets stéréo.
Vérifie la cohérence depthmap + camera_pose + K entre vues gauche/droite.
Lancement : python -m tests.test_reprojection --n_pairs 10 --seed 0
"""
import argparse
import numpy as np


# ---------- utilitaires géométriques (numpy, pas de torch) ----------

def _get_depth_pose_K(view):
    """Extrait (depth HxW float32, cam2world 4x4 float32, K 3x3 float32).
    depthmap est garantie HxW par transpose_to_landscape."""
    K = np.asarray(view['camera_intrinsics'], dtype=np.float32)
    c2w = np.asarray(view['camera_pose'], dtype=np.float32)
    d = np.asarray(view['depthmap'], dtype=np.float32)
    assert d.ndim == 2, f"depthmap inattendue: {d.shape}"
    return d, c2w, K


def _backproject(uv, depth, K):
    """uv: (N,2) float, depth: (N,) float, K: 3x3 -> points (N,3) dans le repère caméra."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (uv[:, 0] - cx) / fx * depth
    y = (uv[:, 1] - cy) / fy * depth
    return np.stack([x, y, depth], axis=-1)


def _project(P, K):
    """P: (N,3) dans le repère caméra -> (uv (N,2), z (N,))."""
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    z = P[:, 2]
    z_safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = fx * P[:, 0] / z_safe + cx
    v = fy * P[:, 1] / z_safe + cy
    return np.stack([u, v], axis=-1), z


def _sample_nearest(depth, uv):
    """Échantillonne depth (H,W) aux pixels uv (N,2) en nearest.
    Retourne (valeurs (N,), u_int (N,), v_int (N,))."""
    H, W = depth.shape
    u = np.clip(np.round(uv[:, 0]).astype(np.int64), 0, W - 1)
    v = np.clip(np.round(uv[:, 1]).astype(np.int64), 0, H - 1)
    return depth[v, u], u, v


def _relative_pose(c2w_L, c2w_R):
    """T_LR telle que P_R = T_LR @ P_L (points en coord caméra)."""
    T_LR = np.linalg.inv(c2w_R) @ c2w_L
    return T_LR


# ---------- cœur du test ----------

def reproject_pair(view_L, view_R):
    dL, c2wL, KL = _get_depth_pose_K(view_L)
    dR, c2wR, KR = _get_depth_pose_K(view_R)
    H, W = dL.shape
    assert dR.shape == (H, W), f"tailles depthmap différentes: {dL.shape} vs {dR.shape}"

    # masque valide : profondeur > 0 et finie dans les deux vues
    valid = np.isfinite(dL) & (dL > 0) & np.isfinite(dR) & (dR > 0)
    # on ignore les bords (évite les projections hors image)
    m = 2
    valid[:m, :] = False
    valid[-m:, :] = False
    valid[:, :m] = False
    valid[:, -m:] = False
    if valid.sum() == 0:
        return None

    vs, us = np.nonzero(valid)
    uv_L = np.stack([us, vs], axis=-1).astype(np.float32)
    dL_valid = dL[vs, us]

    # 1) rétroprojection gauche -> 3D cam L
    P_L = _backproject(uv_L, dL_valid, KL)

    # 2) transformation vers cam R
    T_LR = _relative_pose(c2wL, c2wR)
    P_R = P_L @ T_LR[:3, :3].T + T_LR[:3, 3]

    # 3) projection dans R
    uv_R, z_R = _project(P_R, KR)

    # 4) échantillonnage nearest de la profondeur R
    dR_s, u_int, v_int = _sample_nearest(dR, uv_R)
    ok = np.isfinite(dR_s) & (dR_s > 0)
    if ok.sum() == 0:
        return None

    uv_L = uv_L[ok]; uv_R = uv_R[ok]; z_R = z_R[ok]
    dR_s = dR_s[ok]; dL_valid = dL_valid[ok]

    # 5) rétroprojection depuis R avec profondeur échantillonnée -> retour cam L -> projection L
    P_R2 = _backproject(uv_R, dR_s, KR)
    T_RL = np.linalg.inv(T_LR)
    P_L2 = P_R2 @ T_RL[:3, :3].T + T_RL[:3, 3]
    uv_L2, _ = _project(P_L2, KL)

    # 6) erreur de cycle en pixels
    cycle_err = np.linalg.norm(uv_L2 - uv_L, axis=-1)

    # 7) contrôle rectifié : |Δv| entre pixel gauche et pixel projeté droit
    #    (Spring/TartanAir rectifiés : lignes épipolaires horizontales)
    dv = np.abs(uv_R[:, 1] - uv_L[:, 1])

    # 8) disparité observée vs fx*B/z (rectification horizontale)
    disp_obs = uv_L[:, 0] - uv_R[:, 0]  # doit être > 0
    B = float(np.linalg.norm(T_LR[:3, 3]))
    fx = KL[0, 0]
    disp_th = fx * B / np.maximum(dR_s, 1e-6)
    #disp_th = fx * np.abs(tx) / np.maximum(dR_s, 1e-6)

    # 9) erreur relative de profondeur : z projeté / profondeur droite échantillonnée
    ratio_z = z_R / np.maximum(dR_s, 1e-6)

    R_rel = T_LR[:3, :3]
    return dict(
        cycle_median=float(np.median(cycle_err)),
        cycle_pct_under2=float((cycle_err < 2).mean() * 100),
        dv_median=float(np.median(dv)),
        ratio_z_median=float(np.median(ratio_z)),
        disp_median=float(np.median(disp_obs)),
        disp_th_median=float(np.median(disp_th)),
        baseline=B,
        max_R_minus_I=float(np.max(np.abs(R_rel - np.eye(3)))),
        n_pixels=int(ok.sum()),
    )


# ---------- instanciation des datasets (mêmes args que les tests mono) ----------

def build_datasets():
    from stereo.datasets.stereo_spring import StereoSpringDUSt3R
    from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
    from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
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
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_pairs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    datasets = build_datasets()

    for name, ds in datasets.items():
        n = len(ds)
        idxs = np.sort(rng.choice(n, size=min(args.n_pairs, n), replace=False))
        print(f"\n=== {name} ({n} paires, {len(idxs)} tirées) ===")
        stats = []
        for i in idxs:
            views = ds[int(i)]
            vL, vR = views[0], views[1]
            s = reproject_pair(vL, vR)
            if s is None:
                print(f"  idx={i:5d}: aucun pixel valide")
                continue
            stats.append(s)
            print(f"  idx={i:5d} | cycle_med={s['cycle_median']:.3f}px "
                  f"| <2px={s['cycle_pct_under2']:5.1f}% "
                  f"| |dv|_med={s['dv_median']:.3f} "
                  f"| z_ratio={s['ratio_z_median']:.3f} "
                  f"| disp={s['disp_median']:.2f} (th={s['disp_th_median']:.2f}) "
                  f"| B={s['baseline']:.4f} "
                  f"| max|R-I|={s['max_R_minus_I']:.2e} "
                  f"| n={s['n_pixels']}")

        if stats:
            med_cycle = float(np.median([s['cycle_median'] for s in stats]))
            pct2 = float(np.mean([s['cycle_pct_under2'] for s in stats]))
            med_dv = float(np.median([s['dv_median'] for s in stats]))
            med_ratio = float(np.median([s['ratio_z_median'] for s in stats]))
            print(f"  >>> {name}: cycle_med={med_cycle:.3f}px | <2px={pct2:.1f}% "
                  f"| |dv|_med={med_dv:.3f} | z_ratio={med_ratio:.3f}")
            if med_cycle >= 2:
                print(f"  !! ÉCHEC critère (cycle >= 2px)")
            if abs(med_ratio - 1) > 0.1:
                print(f"  !! ratio_z={med_ratio:.3f} suspect "
                      f"(≈2 ou 0.5 → facteur d'échelle GT à corriger)")
            if med_dv > 1:
                print(f"  !! |dv|={med_dv:.3f} > 1px → non rectifié ou pose suspecte")


if __name__ == '__main__':
    main()
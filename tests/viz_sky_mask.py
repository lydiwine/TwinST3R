# tests/viz_sky_mask.py
"""Overlay du sky mask sur N images par dataset -> tmp/sky_masks/<dataset>/*.png.

Rappel : les images renvoyées par les datasets DUSt3R/MonST3R sont NORMALISÉES
(transform ImgNorm : mean/std ImageNet). Il faut dé-normaliser avant l'affichage,
sinon les zones sombres (murs peu éclairés, ombres) deviennent noires et les
teintes sont faussées. `img_to_uint8` s'en charge.

Le sky mask est explicitement désactivé sur Dynamic Replica (indoor) dans ce
script, indépendamment de ce que fait compute_sky_mask, pour garantir qu'aucune
hallucination n'apparaisse sur ce dataset.

Lancement : python -m tests.viz_sky_mask --n 10 --seed 0
            python -m tests.viz_sky_mask --n 10 --seed 0 --debug
"""
import argparse
import os
import numpy as np
from PIL import Image

from stereo.sky_mask import compute_sky_mask


# Datasets sur lesquels on désactive le sky mask dans la visualisation.
# Dynamic Replica est purement indoor : pas de ciel, et le seuil de profondeur
# peut halluciner sur des murs lointains ou des zones basses. On force off.
DISABLE_SKY_MASK = {'DynamicReplica'}


# Normalisation ImageNet utilisée par le transform des datasets DUSt3R/MonST3R.
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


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


def img_to_uint8(t):
    """Torch CHW ou numpy HWC (normalisé ImageNet) -> HWC uint8.

    Les datasets appliquent un transform de normalisation (ImgNorm de DUSt3R)
    avec mean/std ImageNet. On dé-normalise avant de remettre dans [0, 255].
    """
    if hasattr(t, 'cpu'):
        t = t.detach().cpu().numpy()
    # CHW -> HWC
    if t.ndim == 3 and t.shape[0] in (1, 3):
        t = np.transpose(t, (1, 2, 0))
    t = t.astype(np.float32)

    # Dé-normalisation ImageNet si l'image est en plage "normalisée".
    # Critère : valeurs typiquement dans [-3, +3] et min négatif.
    if t.min() < -0.1:
        # CHW après transpose -> HWC, on applique mean/std sur les 3 canaux
        t = t * _IMAGENET_STD + _IMAGENET_MEAN
        t = np.clip(t, 0.0, 1.0) * 255.0
    elif t.max() <= 1.0:
        # Image déjà dans [0, 1]
        t = np.clip(t, 0.0, 1.0) * 255.0
    # sinon : on suppose déjà dans [0, 255]

    return t.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=10)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=str, default='tmp/sky_masks')
    parser.add_argument('--debug', action='store_true',
                        help="affiche aussi les pixels invalides en bleu")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    datasets = build_datasets()
    os.makedirs(args.out, exist_ok=True)

    for name, ds in datasets.items():
        n = len(ds)
        idxs = np.sort(rng.choice(n, size=min(args.n, n), replace=False))
        subdir = os.path.join(args.out, name)
        os.makedirs(subdir, exist_ok=True)

        # Désactivation explicite du sky mask pour certains datasets.
        # On ne touche pas à SKY_CONFIG global : c'est une décision locale
        # de visualisation, pour garantir l'absence d'hallucinations même si
        # la config du module évolue.
        disable = name in DISABLE_SKY_MASK

        for i in idxs:
            views = ds[int(i)]
            for side, v in zip(('left', 'right'), views):
                img = img_to_uint8(v['img']).copy()

                # --- sky mask ---
                if disable:
                    mask = np.zeros(img.shape[:2], dtype=bool)
                else:
                    mask = np.asarray(v['sky_mask']).astype(bool)
                    assert mask.shape == img.shape[:2], \
                        f"sky_mask {mask.shape} != img {img.shape[:2]}"

                # --- overlay ---
                overlay = img.copy()
                if args.debug:
                    # bleu = pixels invalides (profondeur -1/NaN/<=0)
                    d = np.asarray(v['depthmap'])
                    if d.ndim == 3:
                        d = d[..., 0]
                    invalid = ~(np.isfinite(d) & (d > 0))
                    overlay[invalid] = (
                        0.5 * overlay[invalid]
                        + 0.5 * np.array([0, 0, 255])
                    ).astype(np.uint8)
                # rouge = ciel (mask vide si désactivé)
                overlay[mask] = (
                    0.5 * overlay[mask]
                    + 0.5 * np.array([255, 0, 0])
                ).astype(np.uint8)

                out = os.path.join(subdir, f"{i:04d}_{side}.png")
                Image.fromarray(overlay).save(out)

        print(f"{name}: {len(idxs)} paires -> {subdir}"
              f"{' (sky_mask DISABLED)' if disable else ''}")


if __name__ == '__main__':
    main()
"""
stereo/ablation.py

Construction du critère pour l'étude d'ablation. Les 4 configurations :
    1. L_cross_consistency seule, sky mask ON
    2. L_cross_consistency seule, sky mask OFF
    3. L_geo_stereo seule (sky mask toujours ON, non paramétrable)
    4. L_curriculum : L_geo_stereo, puis L_geo_stereo + alpha * L_cross_consistency
       (sky mask ON ou OFF sur le terme cross, choisi selon le résultat de 1 vs 2)

Le sky mask de L_geo_stereo n'est jamais désactivé : StereoMetricMixin n'est
donc pas modifié. `use_sky_mask` ne concerne que CrossConsistencyLoss.

Ne modifie rien dans dust3r/.
"""
from typing import Optional

from dust3r.losses import ConfLoss, L21, MultiLoss
from stereo.losses import CrossConsistencyLoss, StereoRegr3D_ScaleShiftInv


def build_criterion(use_geo_stereo: bool,
                    use_cross_consistency: bool,
                    use_sky_mask: bool = True,
                    cross_consistency_weight: Optional[float] = None,
                    *,
                    conf_alpha: float = 0.2,
                    regr_class=StereoRegr3D_ScaleShiftInv,
                    pixel_loss=L21) -> MultiLoss:
    """
    Construit le MultiLoss composé :
        use_geo_stereo         -> ConfLoss(regr_class(pixel_loss, norm_mode='avg_dis'), alpha=conf_alpha)
        use_cross_consistency  -> CrossConsistencyLoss(use_sky_mask, stereo_only=True) * cross_consistency_weight

    Args:
        use_sky_mask: s'applique UNIQUEMENT à CrossConsistencyLoss (ignoré si
            use_cross_consistency=False). L_geo_stereo garde toujours son sky mask.
        cross_consistency_weight: alpha du terme cross. Obligatoire (> 0) si
            use_cross_consistency=True, interdit sinon. Choisi par le script
            d'entraînement selon le dataset.
        conf_alpha: alpha de ConfLoss (confiance), sans rapport avec
            cross_consistency_weight.
    """
    if not use_geo_stereo and not use_cross_consistency:
        raise ValueError("build_criterion: au moins une des deux composantes "
                         "(use_geo_stereo, use_cross_consistency) doit être active.")
    if use_cross_consistency:
        if cross_consistency_weight is None or cross_consistency_weight <= 0:
            raise ValueError("build_criterion: use_cross_consistency=True exige "
                             f"cross_consistency_weight > 0 (reçu : {cross_consistency_weight}).")
    elif cross_consistency_weight is not None:
        raise ValueError("build_criterion: cross_consistency_weight fourni "
                         "alors que use_cross_consistency=False.")

    terms = []
    if use_geo_stereo:
        terms.append(ConfLoss(regr_class(pixel_loss, norm_mode='avg_dis'), alpha=conf_alpha))
    if use_cross_consistency:
        terms.append(CrossConsistencyLoss(use_sky_mask=use_sky_mask, stereo_only=True)
                     * cross_consistency_weight)

    criterion = terms[0]
    for term in terms[1:]:
        criterion = criterion + term
    return criterion


def cross_is_active(progress: float, switch_at: float) -> bool:
    """True si L_cross_consistency est active. `progress` et `switch_at` doivent
    être dans la même unité (epoch ou step : l'unité n'est pas figée)."""
    return progress >= switch_at


def build_curriculum_criterion(progress: float,
                               switch_at: float,
                               use_sky_mask: bool,
                               cross_consistency_weight: float,
                               **kwargs) -> MultiLoss:
    """
    Curriculum = switch, sans état :
        progress <  switch_at : L_geo_stereo
        progress >= switch_at : L_geo_stereo + cross_consistency_weight * L_cross_consistency

    Les modules de loss n'ont pas de paramètres entraînables : reconstruire le
    critère au moment du switch ne touche ni le modèle ni l'optimiseur.
    Le script d'entraînement ne doit reconstruire que lorsque
    cross_is_active(...) change de valeur.
    `kwargs` est transmis à build_criterion (conf_alpha, regr_class, pixel_loss).
    """
    active = cross_is_active(progress, switch_at)
    return build_criterion(use_geo_stereo=True,
                           use_cross_consistency=active,
                           use_sky_mask=use_sky_mask,
                           cross_consistency_weight=cross_consistency_weight if active else None,
                           **kwargs)
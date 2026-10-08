# --------------------------------------------------------
# Point d'entrée pour l'entraînement stéréo, en complément de launch.py.
#
# launch.py (dust3r d'origine, jamais modifié) construit train_criterion/
# test_criterion via eval(args.train_criterion) dans l'espace de noms du
# MODULE dust3r.training (qui ne fait que `from dust3r.losses import *`,
# donc ne connaît pas les classes de stereo/).
#
# eval() sans globals/locals explicites utilise les globals de la frame
# appelante, c'est-à-dire le __dict__ du module où la fonction appelante
# est définie. En injectant les classes stereo comme attributs du MODULE
# dust3r.training avant d'appeler train(args), on les rend visibles à cet
# eval() -- sans modifier un seul caractère de dust3r/training.py.
#
# register() (stereo/__init__.py) est supposé déjà enregistrer les classes
# de dataset stéréo dans l'espace de noms résolu par eval(args.train_dataset)
# (cf. dust3r/datasets). À confirmer : voir la question posée dans le chat.
# --------------------------------------------------------
import dust3r.training as training  # le MODULE, pas ses symboles

from stereo import register
from stereo.losses import StereoRegr3D_ScaleShiftInv, CrossConsistencyLoss
# TODO: ajouter ici toute autre classe stéréo référencée depuis
# --train_criterion / --test_criterion (ex. StereoRegr3D, StereoRegr3D_ShiftInv,
# StereoRegr3D_ScaleInv) au fur et à mesure des besoins.

register()  # enregistre StereoSpringDUSt3R / StereoTartanAirDUSt3R / StereoDynamicReplicaDUSt3R

# Injection : on pose les attributs sur l'OBJET MODULE, pas sur ses globals()
# copiés -- training.__dict__ est le même dict que celui vu par eval() dans
# les fonctions définies dans ce module.
training.StereoRegr3D_ScaleShiftInv = StereoRegr3D_ScaleShiftInv
training.CrossConsistencyLoss = CrossConsistencyLoss

if __name__ == '__main__':
    # À partir d'ici, identique à launch.py.
    import croco.utils.misc as misc  # noqa
    import torch
    import torch.backends.cudnn as cudnn
    import numpy as np
    import os

    args = training.get_args_parser()
    args = args.parse_args()
    args.shared_focal = not args.not_shared_focal

    if args.mode.startswith('eval'):
        raise NotImplementedError(
            "launch_stereo.py ne couvre que --mode=train pour l'instant ; "
            "le bloc eval_pose/eval_depth de launch.py n'a pas été recopié "
            "faute d'avoir vu s'il doit aussi passer par les classes stereo."
        )

    training.train(args)
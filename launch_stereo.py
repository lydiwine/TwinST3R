# --------------------------------------------------------
# Entry point for stereo training, complementing launch.py.
#
# launch.py (the original dust3r one, never modified) builds train_criterion / test_criterion with
# eval(args.train_criterion) in the namespace of the MODULE dust3r.training (which only does
# `from dust3r.losses import *`, so it does not know the classes of stereo/).
#
# eval() without explicit globals/locals uses the globals of the calling frame, i.e. the __dict__ of the module where
# the calling function is defined. By injecting the stereo classes as attributes of the MODULE dust3r.training before
# calling train(args), they become visible to that eval() -- without changing a single character of dust3r/training.py.
#
# register() (stereo/__init__.py) registers the stereo dataset classes in the namespace resolved by
# eval(args.train_dataset) (see dust3r/datasets).
# --------------------------------------------------------
import dust3r.training as training  # the MODULE, not its symbols

from stereo import register
from stereo.utils import assert_stereo_only
from stereo.losses import StereoRegr3D_ScaleShiftInv, CrossConsistencyLoss
# TODO: add here any other stereo class referenced from --train_criterion / --test_criterion
# (e.g. StereoRegr3D, StereoRegr3D_ShiftInv, StereoRegr3D_ScaleInv) as needed.

register()  # registers StereoSpringDUSt3R / StereoTartanAirDUSt3R / StereoDynamicReplicaDUSt3R

# Injection: set the attributes on the module OBJECT, not on a copy of its globals() --
# training.__dict__ is the same dict as the one seen by eval() in the functions defined in that module.
training.StereoRegr3D_ScaleShiftInv = StereoRegr3D_ScaleShiftInv
training.CrossConsistencyLoss = CrossConsistencyLoss

# The .glb visualisation written at batch 0 of every train / test epoch is a side output. Its gt branch fails when the
# valid mask of that sample is empty (zero-size array in dust3r/viz.py uint8). dust3r/training.py binds the function with
# "from dust3r.inference import visualize_results" and resolves it in its module globals at call time, so replacing the
# attribute on the module covers the train and the test call sites. The return value is only read when --wandb is set.
_orig_visualize_results = training.visualize_results


def _safe_visualize_results(*args, **kwargs):
    try:
        return _orig_visualize_results(*args, **kwargs)
    except Exception as e:  # visualisation must never stop a multi-day run; the reason is printed in the log
        print(f"[launch_stereo] visualisation skipped ({kwargs.get('visualize_type')}): {type(e).__name__}: {e}")
        return None


training.visualize_results = _safe_visualize_results

# Stereo runs only: dust3r/training.py builds every train / test loader with build_dataset(), resolved in its module
# globals at call time. The wrapper checks each built dataset and stops the run before the first iteration if a
# temporal dataset was given.
_orig_build_dataset = training.build_dataset


def _stereo_only_build_dataset(dataset, *args, **kwargs):
    loader = _orig_build_dataset(dataset, *args, **kwargs)
    assert_stereo_only(loader.dataset, dataset)
    return loader


training.build_dataset = _stereo_only_build_dataset

if __name__ == '__main__':
    # From here on, identical to launch.py.
    import croco.utils.misc as misc  # noqa
    import torch
    import torch.backends.cudnn as cudnn
    import numpy as np
    import os

    args = training.get_args_parser()
    args = args.parse_args()

    if args.mode.startswith('eval'):
        raise NotImplementedError(
            "launch_stereo.py only covers --mode=train for now; "
            "the eval_pose / eval_depth block of launch.py was not copied "
            "because it was not checked whether it must also go through the stereo classes."
        )

    training.train(args)
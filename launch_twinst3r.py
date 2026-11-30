"""
TwinST3R entry point for training (stereo or temporal) and depth evaluation, on top of MonST3R's launch.py.

dust3r/training.py builds datasets and losses by evaluating the --train_dataset / --test_dataset /
--train_criterion / --test_criterion strings in the namespaces of dust3r.datasets and dust3r.training, which only
know the MonST3R classes. This file adds the TwinST3R classes to those modules at run time, then runs launch.py
unchanged. No file of dust3r/ is modified.

--twinst3r_mode is required and must match the datasets: every train / test dataset is checked when it is built,
and the run stops before the first iteration if one of them belongs to the other mode.

Usage (from the repo root):
    torchrun --nproc_per_node=2 --master_port=29604 launch_twinst3r.py --twinst3r_mode stereo --mode=train ...
    torchrun --nproc_per_node=2 --master_port=29604 launch_twinst3r.py --twinst3r_mode temporal --mode=train ...
    --mode=eval_depth works in both modes; --mode=eval_pose only in temporal mode.
"""
import argparse
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def register_twinst3r():
    """Makes the TwinST3R datasets and losses usable in the dataset / criterion strings."""
    import dust3r.training as training
    import dust3r.datasets as dust3r_datasets
    from stereo import register
    from stereo.losses import StereoRegr3D, StereoRegr3D_ScaleShiftInv
    from temporal.temporal_dr import DynamicReplicaTemporalValid

    register()  # the 5 Stereo*DUSt3R dataset classes
    dust3r_datasets.DynamicReplicaTemporalValid = DynamicReplicaTemporalValid
    training.StereoRegr3D = StereoRegr3D
    training.StereoRegr3D_ScaleShiftInv = StereoRegr3D_ScaleShiftInv


def protect_visualization():
    """The .glb export done at each train / test epoch fails on a sample with no valid pixel; skip it instead."""
    import dust3r.training as training
    original = training.visualize_results

    def safe_visualize_results(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except Exception as e:  # a side output must never stop a multi-day run; the reason goes to the log
            print(f"[launch_twinst3r] visualisation skipped ({kwargs.get('visualize_type')}): {type(e).__name__}: {e}")
            return None

    training.visualize_results = safe_visualize_results


def check_dataset_mode(stereo):
    """Checks every train / test dataset against --twinst3r_mode when dust3r/training.py builds it."""
    import dust3r.training as training
    from stereo.utils import assert_dataset_mode
    original = training.build_dataset

    def checked_build_dataset(dataset, *args, **kwargs):
        loader = original(dataset, *args, **kwargs)
        assert_dataset_mode(loader.dataset, dataset, stereo)
        return loader

    training.build_dataset = checked_build_dataset


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--twinst3r_mode', choices=['stereo', 'temporal'], required=True,
                        help='stereo: left/right pairs, metric loss; temporal: MonST3R training (frames t, t+k)')
    twinst3r_args, launch_args = parser.parse_known_args()
    stereo = twinst3r_args.twinst3r_mode == 'stereo'

    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument('--mode', default='train')
    if stereo and peek.parse_known_args(launch_args)[0].mode == 'eval_pose':
        sys.exit('launch_twinst3r.py: --mode=eval_pose is not available in stereo mode yet '
                 '(the global alignment is not adapted to stereo pairs).')

    os.chdir(ROOT)  # dataset paths in the commands are relative to the repo root
    sys.path.insert(0, str(ROOT))
    register_twinst3r()
    protect_visualization()
    check_dataset_mode(stereo)

    # run MonST3R's launch.py unchanged, with the remaining arguments
    sys.argv = [str(ROOT / 'launch.py')] + launch_args
    runpy.run_path(str(ROOT / 'launch.py'), run_name='__main__')


if __name__ == '__main__':
    main()

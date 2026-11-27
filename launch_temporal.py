"""
Launcher for REAL temporal (classic MonST3R) runs on this machine.

Why this file exists: the stock launch.py cannot build "DynamicReplicaTemporalValid" (the loader that reads
data/dr_v2/valid, see temporal/temporal_dr.py) because dust3r/ must not be modified. This wrapper registers the class on
the dust3r.datasets module (the namespace in which --train_dataset / --test_dataset strings are eval'ed), then runs the
repo's own launch.py unchanged, with the same command-line arguments.

It also enforces the exclusive modes: it refuses to start if any argument mentions a Stereo class or criterion.

Usage (from the repo root, exactly like launch.py):
    torchrun --nproc_per_node=2 --master_port=29604 launch_temporal.py --mode=train --train_dataset=... [...]
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                       # dataset paths of the real commands are relative to the repo root
sys.path.insert(0, str(ROOT))

# exclusive modes: no stereo dataset / criterion in a temporal run
if any('Stereo' in a for a in sys.argv[1:]):
    sys.exit('launch_temporal.py: a Stereo dataset or criterion was found in the arguments; '
             'stereo and temporal modes are exclusive (use launch_stereo.py for stereo runs).')

import dust3r.training  # noqa: E402,F401  (sets up the croco import path, as launch.py does)
import dust3r.datasets as dust3r_datasets  # noqa: E402
from temporal.temporal_dr import DynamicReplicaTemporalValid  # noqa: E402

dust3r_datasets.DynamicReplicaTemporalValid = DynamicReplicaTemporalValid

# The .glb visualisation written at batch 0 of every train / test epoch is a side output. Its gt branch fails when the
# valid mask of that sample is empty (zero-size array in dust3r/viz.py uint8), which killed the first run during the final
# evaluation. dust3r/training.py binds the function with "from dust3r.inference import visualize_results" and resolves it
# at call time in its own module globals, so replacing the attribute here (dust3r/ stays untouched) covers the train and
# the test call sites. The return value is only read when --wandb is set (it is not for this run).
_orig_visualize_results = dust3r.training.visualize_results


def _safe_visualize_results(*args, **kwargs):
    try:
        return _orig_visualize_results(*args, **kwargs)
    except Exception as e:  # visualisation must never stop a multi-day run; the reason is printed in the log
        print(f"[launch_temporal] visualisation skipped ({kwargs.get('visualize_type')}): {type(e).__name__}: {e}")
        return None


dust3r.training.visualize_results = _safe_visualize_results

launch_py = ROOT / 'launch.py'
sys.argv[0] = str(launch_py)
runpy.run_path(str(launch_py), run_name='__main__')

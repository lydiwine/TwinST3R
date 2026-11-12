"""
Preprocessing script for Dynamic Replica v2 — MonST3R evaluation (left camera only)

Produces inside each sequence folder:
  - images_90/   : N subsampled RGB frames (000000.png ...)
  - depth_90/    : corresponding GT depth maps (direct copy of .geometric.png)
  - gt_traj.txt  : camera poses in Replica format (cam2world, 12 values/line)

Output lives alongside the original data — no conflict because:
  original : images/  depths/
  produced : images_90/  depth_90/  gt_traj.txt

Usage:
    python datasets_preprocess/prepare_dr_v2.py [--n_frames 90]

Re-entrant: already-complete sequences are skipped automatically.
"""

import argparse
import gzip
import json
import shutil
import numpy as np
from pathlib import Path
from collections import defaultdict


# --------------------------------------------------------------------------- #
# Configuration (paths)
# --------------------------------------------------------------------------- #
REPO_ROOT = Path(__file__).resolve().parents[1]
DR_V2_ROOT = REPO_ROOT / "data" / "dr_v2" / "valid"
# output lives inside DR_V2_ROOT — images_90/ and depth_90/ distinguish
# preprocessed files from originals (images/ and depths/)

# Set to a list of sequence names to process only a subset, e.g. ["e0ff8f-3_obj"]
# Set to None to process all sequences
SEQ_LIST = None


# --------------------------------------------------------------------------- #
# Arguments (only n_frames is configurable)
# --------------------------------------------------------------------------- #

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare DR v2 for MonST3R eval")
    parser.add_argument(
        "--n_frames", type=int, default=90,
        help="Frames to keep per sequence (default: 90, matching TUM/Bonn protocol)",
    )
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Load annotations
# --------------------------------------------------------------------------- #

def load_annotations(jgz_path):
    """
    Load frame_annotations_valid.jgz.
    Returns: dict  seq_name -> camera_name -> [frame_dicts sorted by frame_number]
    """
    print(f"Loading {jgz_path} ...")
    with gzip.open(jgz_path, "rt", encoding="utf8") as f:
        data = json.load(f)
    print(f"  {len(data)} entries found")

    index = defaultdict(lambda: defaultdict(list))
    for entry in data:
        index[entry["sequence_name"]][entry["camera_name"]].append(entry)

    for seq in index:
        for cam in index[seq]:
            index[seq][cam].sort(key=lambda x: x["frame_number"])

    return index


# --------------------------------------------------------------------------- #
# Pose conversion: PyTorch3D world2cam -> Replica cam2world (12 values/line)
# --------------------------------------------------------------------------- #

def viewpoint_to_replica_row(viewpoint):
    """
    DR v2 / PyTorch3D convention:
        R : (3,3) world2cam rotation
        T : (3,)  world2cam translation  (T = R @ cam_center)

    Replica format read by load_replica_traj() in dust3r/utils/vo_eval.py:
        cam2world [R_c2w | t_c2w] flattened to 12 values per line.

        R_c2w = R_w2c.T
        t_c2w = -R_w2c.T @ T_w2c
    """
    R_w2c = np.array(viewpoint["R"], dtype=np.float64)
    T_w2c = np.array(viewpoint["T"], dtype=np.float64)
    R_c2w = R_w2c.T
    t_c2w = -R_w2c.T @ T_w2c
    return np.concatenate([
        R_c2w[0], [t_c2w[0]],
        R_c2w[1], [t_c2w[1]],
        R_c2w[2], [t_c2w[2]],
    ])


# --------------------------------------------------------------------------- #
# Subsampling (mirrors prepare_tum.py: frames[::stride][:n_frames])
# --------------------------------------------------------------------------- #

def subsample_frames(frames, n_frames):
    total = len(frames)
    if total <= n_frames:
        return frames
    stride = max(1, total // n_frames)
    return frames[::stride][:n_frames]


# --------------------------------------------------------------------------- #
# Process one sequence
# --------------------------------------------------------------------------- #

def process_sequence(frames_left, dr_v2_root, seq_dir, n_frames):
    frames    = subsample_frames(frames_left, n_frames)
    n         = len(frames)
    img_out   = seq_dir / "images_90"
    depth_out = seq_dir / "depth_90"
    img_out.mkdir(exist_ok=True)
    depth_out.mkdir(exist_ok=True)

    gt_rows      = []
    depth_errors = []

    for i, frame in enumerate(frames):
        fname = f"{i:06d}"

        # ── RGB ────────────────────────────────────────────────────────────
        img_src = dr_v2_root / frame["image"]["path"]
        img_dst = img_out / f"{fname}.png"
        if not img_src.exists():
            raise FileNotFoundError(f"Image not found: {img_src}")
        if not img_dst.exists():
            shutil.copy(str(img_src), str(img_dst))

        # ── GT pose ────────────────────────────────────────────────────────
        gt_rows.append(viewpoint_to_replica_row(frame["viewpoint"]))

        # ── GT depth (.geometric.png — float16-in-uint16, no conversion needed)
        depth_src = dr_v2_root / frame["depth"]["path"]
        depth_dst = depth_out / f"{fname}.png"
        if not depth_src.exists():
            depth_errors.append(str(depth_src))
        elif not depth_dst.exists():
            shutil.copy(str(depth_src), str(depth_dst))

    # ── gt_traj.txt ────────────────────────────────────────────────────────
    gt_traj_path = seq_dir / "gt_traj.txt"
    if not gt_traj_path.exists():
        np.savetxt(str(gt_traj_path), np.stack(gt_rows), fmt="%.10f")

    if depth_errors:
        print(f"    WARNING: {len(depth_errors)} depth files missing")

    return n


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    args = parse_args()

    jgz_path = DR_V2_ROOT / "frame_annotations_valid.jgz"
    assert DR_V2_ROOT.exists(), f"Not found: {DR_V2_ROOT}"
    assert jgz_path.exists(),   f"Not found: {jgz_path}"

    index     = load_annotations(jgz_path)
    seq_names = sorted(SEQ_LIST if SEQ_LIST else index.keys())
    print(f"Sequences to process: {len(seq_names)}")

    results = []
    for seq_name in seq_names:
        if "left" not in index[seq_name]:
            print(f"  SKIP {seq_name}: no left camera")
            continue

        frames_left = index[seq_name]["left"]
        seq_dir     = DR_V2_ROOT / f"{seq_name}_source_left"

        if not seq_dir.exists():
            print(f"  SKIP {seq_name}: folder not found ({seq_dir})")
            continue

        # ── Skip guard (sequence already fully processed) ──────────────────
        n_expected = min(len(frames_left), args.n_frames)
        if (
            (seq_dir / "gt_traj.txt").exists()
            and len(list((seq_dir / "images_90").glob("*.png"))) == n_expected
            and len(list((seq_dir / "depth_90").glob("*.png")))  == n_expected
        ):
            print(f"  [{seq_name}] already complete — skipping")
            results.append((seq_name, n_expected, "OK"))
            continue

        print(f"  [{seq_name}] {len(frames_left)} frames -> {args.n_frames} ...")
        try:
            n = process_sequence(frames_left, DR_V2_ROOT, seq_dir, args.n_frames)
            results.append((seq_name, n, "OK"))
            print(f"    OK — {n} frames")
        except Exception as e:
            results.append((seq_name, 0, str(e)))
            print(f"    ERROR: {e}")

    # ── Summary ────────────────────────────────────────────────────────────
    ok   = [(s, n) for s, n, st in results if st == "OK"]
    errs = [(s, e) for s, _, e in results if e != "OK"]
    print("\n" + "=" * 60)
    print(f"Done: {len(ok)}/{len(results)} sequences OK  |  "
          f"total frames: {sum(n for _, n in ok)}")
    for s, e in errs:
        print(f"  ERROR {s}: {e}")


if __name__ == "__main__":
    main()
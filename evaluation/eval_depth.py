"""
Depth evaluation of MonST3R checkpoints (classic / temporal / stereo) with one common protocol.

P1 (single-frame, same as dust3r/depth_eval.py::eval_mono_depth):
    the view-1 image is duplicated, the pair is symmetrized, depth = mean over both directions of pred1 z.
P2 (native pair): one NON-symmetrized pair (view1, view2), depth = pred1 z (view 1 in its own camera frame).
    classic / temporal: view2 = frame t+1      stereo: view2 = right image at time t

Data (same frames and same GT for every model):
    sintel: data/sintel/training/clean (23 seqs, last frame of each seq dropped -> 1041 frames),
            GT data/sintel/training/depth (*.dpt). Stereo right view: data/sintel_stereo/training/clean_right.
            (clean left images were checked byte-identical between data/sintel and data/sintel_stereo)
    kitti : KITTI Stereo 2015 training, frame _10 of the 200 ids, GT = fx * B / disp_occ_0 with B = 0.54.
            temporal view2 = image_2/<id>_11.png, stereo view2 = image_3/<id>_10.png

Images: dust3r load_images(size=512, crop=False) -> full field of view, resized to multiples of 16.
Metrics, computed PER IMAGE on the pixels with 0 < GT depth < max_depth (80 m):
    A0 = no alignment: metric depth, errors in metres (same formulas as dust3r.depth_eval.depth_evaluation).
    A1 = median scaling (depth_evaluation default branch), A2 = scale & shift (align_with_lad2=True, as in
    depth_metric.ipynb). A1 / A2 compare the shape of the depth map once the scale is corrected; only A0 shows
    whether the scale itself is right.
    scale_ratio = median(pred) / median(GT) on the same pixels (about 1 for a metric prediction).
    The prediction is resized to the GT size with cv2.INTER_CUBIC (as in depth_metric.ipynb).
Aggregation: mean weighted by valid pixels (as in depth_metric.ipynb).

Usage (from the repo root):
    CUDA_VISIBLE_DEVICES=0 python evaluation/eval_depth.py --kind temporal --protocol P2 --dataset sintel \
        --ckpt results/MonST3R_TA-S-DR_ViTLarge_BaseDecoder_512_dpt_scratch_temporal/checkpoint-final.pth \
        --output_dir results/eval_depth/P2/sintel/temporal
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                      # every data path below is relative to the repo root
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

import dust3r.utils.path_to_croco  # noqa: E402,F401  (puts croco on sys.path, as dust3r does)
from dust3r.model import AsymmetricCroCo3DStereo  # noqa: E402
from dust3r.inference import inference  # noqa: E402
from dust3r.image_pairs import make_pairs  # noqa: E402
from dust3r.utils.image import load_images  # noqa: E402
from dust3r.depth_eval import depth_evaluation  # noqa: E402
from dust3r.datasets.sintel import depth_read as sintel_depth_read  # noqa: E402
from dust3r.eval_metadata import dataset_metadata  # noqa: E402
from stereo.datasets.stereo_kitti import read_kitti_disparity, read_kitti_calib  # noqa: E402  (GT readers only)

# Architecture shared by the three checkpoints (checked against ckpt['args'].model, whitespace ignored)
EXPECTED_MODEL = ("AsymmetricCroCo3DStereo(pos_embed='RoPE100', patch_embed_cls='ManyAR_PatchEmbed', "
                  "img_size=(512, 512), head_type='dpt', output_mode='pts3d', depth_mode=('exp', -inf, inf), "
                  "conf_mode=('exp', 1, inf), enc_embed_dim=1024, enc_depth=24, enc_num_heads=16, "
                  "dec_embed_dim=768, dec_depth=12, dec_num_heads=12, freeze='encoder')")
SINTEL_SEQ14 = list(dataset_metadata['sintel']['seq_list'])   # subset used by MonST3R (eval_metadata.py)
EXPECTED_COUNT = {'sintel': 1041, 'kitti': 200}
ALIGNS = {'A0_metric': None, 'A1_median': {}, 'A2_lad2': {'align_with_lad2': True}}   # None: no alignment
METRIC_KEYS = ['Abs Rel', 'Sq Rel', 'RMSE', 'Log RMSE', 'δ < 1.25', 'δ < 1.25^2', 'δ < 1.25^3']


def get_args():
    p = argparse.ArgumentParser('MonST3R depth evaluation (P1 / P2)')
    p.add_argument('--kind', required=True, choices=['classic', 'temporal', 'stereo'])
    p.add_argument('--protocol', required=True, choices=['P1', 'P2'])
    p.add_argument('--dataset', required=True, choices=['sintel', 'kitti'])
    p.add_argument('--ckpt', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--sintel_root', default='data/sintel/training')
    p.add_argument('--sintel_stereo_root', default='data/sintel_stereo/training')
    p.add_argument('--kitti_root', default='data/kitti_stereo_2015/training')
    p.add_argument('--kitti_baseline', type=float, default=0.54)
    p.add_argument('--max_depth', type=float, default=80.0)
    p.add_argument('--limit', type=int, default=0, help='evaluate only the first N frames (smoke test)')
    p.add_argument('--save_npy', action='store_true', help='also save the raw predicted depth maps')
    return p.parse_args()


# ----------------------------------------------------------------------------- frame lists
def sintel_items(args):
    items = []
    clean = Path(args.sintel_root) / 'clean'
    for seq_dir in sorted(p for p in clean.iterdir() if p.is_dir()):
        seq = seq_dir.name
        frames = sorted(seq_dir.glob('frame_*.png'))
        for f, f_next in zip(frames[:-1], frames[1:]):        # last frame has no t+1 -> dropped
            assert int(f_next.stem[6:]) == int(f.stem[6:]) + 1, f'non consecutive frames: {f} {f_next}'
            items.append(dict(
                seq=seq, frame=f.stem,
                view1=str(f),
                view2_temporal=str(f_next),
                view2_stereo=str(Path(args.sintel_stereo_root) / 'clean_right' / seq / f.name),
                gt=str(Path(args.sintel_root) / 'depth' / seq / (f.stem + '.dpt'))))
    return items


def kitti_items(args):
    root = Path(args.kitti_root)
    ids = sorted(p.name[:-len('_10.png')] for p in (root / 'disp_occ_0').glob('*_10.png'))
    return [dict(
        seq=i, frame='10',
        view1=str(root / 'image_2' / f'{i}_10.png'),
        view2_temporal=str(root / 'image_2' / f'{i}_11.png'),
        view2_stereo=str(root / 'image_3' / f'{i}_10.png'),
        gt=str(root / 'disp_occ_0' / f'{i}_10.png'),
        calib=str(root / 'calib_cam_to_cam' / f'{i}.txt')) for i in ids]


def load_gt(item, args):
    """GT depth in metres, invalid pixels = -1 (masked by depth_evaluation through gt > 0)."""
    if args.dataset == 'sintel':
        d = sintel_depth_read(item['gt']).astype(np.float32)
        d[~np.isfinite(d)] = -1
        return d
    disp = read_kitti_disparity(item['gt'])
    fx = float(read_kitti_calib(item['calib'])['P_rect_02'][0, 0])
    d = np.full(disp.shape, -1, dtype=np.float32)
    m = disp > 0
    d[m] = (fx * args.kitti_baseline / disp[m]).astype(np.float32)
    return d


# ----------------------------------------------------------------------------- model
def build_model(args, device):
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    ck_args = ckpt.get('args')
    model_str = getattr(ck_args, 'model', None)
    if model_str is None or ''.join(model_str.split()) != ''.join(EXPECTED_MODEL.split()):
        sys.exit(f'unexpected model string in {args.ckpt}:\n{model_str}')

    # guard against swapped checkpoints: a stereo checkpoint must have been trained on Stereo* datasets, and only it
    train_ds = getattr(ck_args, 'train_dataset', '') or ''
    if args.kind in ('temporal', 'stereo') and (('Stereo' in train_ds) != (args.kind == 'stereo')):
        sys.exit(f'--kind {args.kind} does not match the training datasets of {args.ckpt}: {train_ds}')
    epoch = ckpt.get('epoch')
    if args.kind in ('temporal', 'stereo') and epoch != 50:
        sys.exit(f'{args.ckpt} is at epoch {epoch}, expected 50 (use checkpoint-final.pth)')

    model = eval(model_str, {'AsymmetricCroCo3DStereo': AsymmetricCroCo3DStereo, 'inf': float('inf')})
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    if missing:
        sys.exit(f'{len(missing)} missing keys when loading {args.ckpt}, e.g. {missing[:5]}')
    print(f'loaded {args.ckpt} | epoch={epoch} | unexpected keys: {len(unexpected)}')
    del ckpt
    model.to(device).eval()
    return model, epoch, train_ds


# ----------------------------------------------------------------------------- inference
def load_view(path, idx):
    assert os.path.isfile(path), f'missing image: {path}'
    img = load_images([path], size=512, verbose=False, crop=False)[0]   # no_crop: full field of view
    img['idx'] = idx
    return img


def predict_depth(model, device, item, args):
    v1 = load_view(item['view1'], 0)
    if args.protocol == 'P1':
        # identical to eval_mono_depth: duplicated image, symmetrized pair, mean of pred1 z over both directions
        v2 = deepcopy(v1)
        v2['idx'] = 1
        pairs = make_pairs([v1, v2], symmetrize=True, prefilter=None)
        out = inference(pairs, model, device, batch_size=1, verbose=False)
        depth = out['pred1']['pts3d'][..., -1].mean(dim=0)
    else:
        key = 'view2_stereo' if args.kind == 'stereo' else 'view2_temporal'
        v2 = load_view(item[key], 1)
        assert np.array_equal(v1['true_shape'], v2['true_shape']), f'view size mismatch for {item}'
        # one non-symmetrized pair: pred1 is view 1 in its own camera frame
        out = inference([(v1, v2)], model, device, batch_size=1, verbose=False)
        depth = out['pred1']['pts3d'][0, ..., -1]
    return depth.float().cpu().numpy()


# ----------------------------------------------------------------------------- metrics without alignment
def metric_depth_evaluation(pred, gt, max_depth):
    """Depth metrics of dust3r.depth_eval.depth_evaluation, same pixel mask, but WITHOUT any alignment."""
    mask = (gt > 0) & (gt < max_depth)
    p, g = pred[mask].astype(np.float64), gt[mask].astype(np.float64)
    res = {'valid_pixels': int(mask.sum())}
    if p.size == 0:
        return {**{k: float('nan') for k in METRIC_KEYS}, **res}
    res['Abs Rel'] = float(np.mean(np.abs(p - g) / g))
    res['Sq Rel'] = float(np.mean((p - g) ** 2 / g))
    res['RMSE'] = float(np.sqrt(np.mean((p - g) ** 2)))
    p = np.maximum(p, 1e-5)   # avoid log(0), as in depth_evaluation
    res['Log RMSE'] = float(np.sqrt(np.mean((np.log(p) - np.log(g)) ** 2)))
    ratio = np.maximum(p / g, g / p)
    for k, t in (('δ < 1.25', 1.25), ('δ < 1.25^2', 1.25 ** 2), ('δ < 1.25^3', 1.25 ** 3)):
        res[k] = float(np.mean(ratio < t))
    return res


def scale_ratio(pred, gt, max_depth):
    mask = (gt > 0) & (gt < max_depth)
    return float(np.median(pred[mask]) / np.median(gt[mask])) if mask.any() else float('nan')


# ----------------------------------------------------------------------------- aggregation
def weighted_mean(rows, align, seqs=None):
    sel = [r for r in rows if r['align'] == align and (seqs is None or r['seq'] in seqs)
           and r['valid_pixels'] > 0]
    if not sel:
        return None
    w = np.array([r['valid_pixels'] for r in sel], dtype=np.float64)
    res = {k: float(np.average([r[k] for r in sel], weights=w)) for k in METRIC_KEYS}
    res['scale_ratio_median'] = float(np.median([r['scale_ratio'] for r in sel]))
    res['n_frames'] = len(sel)
    res['valid_pixels'] = int(w.sum())
    return res


def main():
    args = get_args()
    if args.kind == 'stereo' and args.protocol == 'P1':
        sys.exit('P1 is evaluated for classic and temporal only (protocol decision)')
    if not torch.cuda.is_available():
        sys.exit('CUDA not available')
    device = torch.device('cuda')
    torch.backends.cudnn.benchmark = False

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = sintel_items(args) if args.dataset == 'sintel' else kitti_items(args)
    if len(items) != EXPECTED_COUNT[args.dataset]:
        sys.exit(f'{len(items)} frames found for {args.dataset}, expected {EXPECTED_COUNT[args.dataset]}')
    if args.limit > 0:
        items = items[:args.limit]
    print(f'{args.protocol} | {args.dataset} | kind={args.kind} | {len(items)} frames')

    model, epoch, train_ds = build_model(args, device)
    torch.cuda.reset_peak_memory_stats()
    mem_iter10 = None
    rows, n_nonfinite = [], 0
    t0 = time.time()

    for it, item in enumerate(tqdm(items, mininterval=10)):
        pred = predict_depth(model, device, item, args)
        if not np.isfinite(pred).all():
            print(f'[nonfinite] prediction contains nan/inf: {item["seq"]} {item["frame"]}')
            n_nonfinite += 1
        if args.save_npy:
            d = out_dir / 'npy' / item['seq']
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f'{item["frame"]}.npy', pred)

        gt = load_gt(item, args)
        pred_r = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
        ratio = scale_ratio(pred_r, gt, args.max_depth)
        for align, kw in ALIGNS.items():
            if kw is None:
                res = metric_depth_evaluation(pred_r, gt, args.max_depth)
            else:
                res, _, _, _ = depth_evaluation(pred_r.copy(), gt.copy(), max_depth=args.max_depth,
                                                use_gpu=True, **kw)
            row = dict(seq=item['seq'], frame=item['frame'], align=align,
                       pred_h=pred.shape[0], pred_w=pred.shape[1], scale_ratio=ratio)
            row.update({k: float(res[k]) for k in METRIC_KEYS})
            row['valid_pixels'] = int(res['valid_pixels'])
            if not all(math.isfinite(row[k]) for k in METRIC_KEYS):
                print(f'[nonfinite] metric nan/inf: {item["seq"]} {item["frame"]} {align}')
                n_nonfinite += 1
            rows.append(row)
        if it == 10:
            mem_iter10 = torch.cuda.memory_allocated()

    # ---- outputs
    with open(out_dir / 'per_frame.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {a: {'all': weighted_mean(rows, a)} for a in ALIGNS}
    if args.dataset == 'sintel':
        for a in ALIGNS:
            summary[a]['seq14'] = weighted_mean(rows, a, set(SINTEL_SEQ14))

    total = torch.cuda.get_device_properties(device).total_memory
    peak = torch.cuda.max_memory_allocated()
    mem_end = torch.cuda.memory_allocated()
    growth = None if mem_iter10 in (None, 0) else (mem_end - mem_iter10) / mem_iter10
    info = dict(kind=args.kind, protocol=args.protocol, dataset=args.dataset, ckpt=args.ckpt, epoch=epoch,
                train_dataset=train_ds, n_frames=len(items), n_nonfinite=n_nonfinite,
                max_depth=args.max_depth, kitti_baseline=args.kitti_baseline if args.dataset == 'kitti' else None,
                crop=False, peak_mem_frac=peak / total, mem_growth_after_iter10=growth,
                seconds=round(time.time() - t0, 1), limit=args.limit)
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(dict(info=info, metrics=summary), f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'peak GPU memory: {100 * peak / total:.1f}% | growth after iter 10: '
          f'{"n/a" if growth is None else f"{100 * growth:.2f}%"} | nonfinite: {n_nonfinite} | '
          f'{info["seconds"]} s')
    ok = n_nonfinite == 0 and peak / total < 0.90 and (growth is None or growth < 0.05)
    print('EVAL_OK' if ok else 'EVAL_FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

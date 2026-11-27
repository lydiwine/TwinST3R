#!/usr/bin/env python
"""
Builds results/smoke_100it/report.md from the files written by tests/smoke_100it.py
(<config>/metrics.csv, summary.json, failure_rank*.json, stdout.log). Needs only numpy.

It reports NUMBERS. The only pass/fail marks use thresholds that were given explicitly:
  - criterion 1: every loss / grad-norm value is finite
  - criterion 3: max_memory_allocated growth after iteration 10 < 5 %, no monotone growth of the allocated memory,
                 peak < 90 % of each GPU's VRAM
  - criterion 4: 0 warnings K_L != K_R
Criterion 2 (loss decreases) and 5 (time) have no threshold: values only (marked with 'i').

Usage:  python tests/smoke_report.py [--root results/smoke_100it] [--real_samples 24000 --real_epochs 50]
"""
import argparse
import csv
import glob
import json
import math
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np

CONFIGS = ['C0', 'C1', 'C2', 'C3', 'C4', 'C5']
OK, KO, INFO, NA = 'OK', 'KO', 'i', '-'


def read_rows(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def col(rows, name):
    out = []
    for r in rows:
        v = r.get(name, '')
        out.append(float(v) if v not in ('', None) else float('nan'))
    return np.array(out, dtype=float)


def ranks_of(rows):
    return sorted(int(m.group(1)) for c in rows[0] for m in [re.fullmatch(r'max_alloc_cum_r(\d+)', c)] if m)


def linfit(x, y):
    """slope, standard error of the slope, t statistic (ordinary least squares)."""
    n = len(x)
    if n < 3:
        return float('nan'), float('nan'), float('nan')
    xm, ym = x.mean(), y.mean()
    sxx = ((x - xm) ** 2).sum()
    slope = ((x - xm) * (y - ym)).sum() / sxx
    resid = y - (ym + slope * (x - xm))
    se = math.sqrt((resid ** 2).sum() / (n - 2) / sxx)
    return slope, se, (slope / se if se > 0 else float('inf'))


def crit_finite(rows, summary):
    bad = np.zeros(len(rows), dtype=bool)
    for c in rows[0]:
        if c == 'loss' or re.fullmatch(r'loss_r\d+', c):
            bad |= ~np.isfinite(col(rows, c))
    bad_loss = int(bad.sum())                      # number of STEPS with a non-finite loss on any rank
    upd = col(rows, 'updated') == 1
    bad_grad = int((~np.isfinite(col(rows, 'grad_norm')[upd])).sum())
    skipped = int(np.nansum(col(rows, 'step_skipped')))
    ok = bad_loss == 0 and bad_grad == 0
    note = (f'steps with non-finite loss: {bad_loss}, steps with non-finite grad-norm: {bad_grad}, '
            f'GradScaler-skipped steps: {skipped}')
    return (OK if ok else KO), note


def crit_loss(rows):
    x_all = col(rows, 'loss')
    keep = np.isfinite(x_all)                      # non-finite steps are reported by criterion 1, ignored here
    x, steps = x_all[keep], np.arange(len(x_all), dtype=float)[keep]
    n = len(x)
    if n < 4:
        return INFO, 'not enough finite steps'
    w = min(10, n // 2)
    first, last = x[:w].mean(), x[-w:].mean()
    slope, se, t = linfit(steps, x)
    rolling = np.convolve(x, np.ones(w) / w, mode='valid')
    return INFO, (f'window={w}: first={first:.4g} -> last={last:.4g} (delta {last - first:+.3g}, '
                  f'{(last - first) / abs(first) * 100 if first else float("nan"):+.1f} %); '
                  f'slope={slope:+.3g}/step (t={t:+.1f}); rolling-mean min={rolling.min():.4g} '
                  f'at step {int(rolling.argmin()) + w - 1}. (ConfLoss may be negative)')


def crit_memory(rows, summary):
    n = len(rows)
    if n < 12:
        return NA, 'fewer than 12 steps: not evaluated'
    gpus = (summary or {}).get('gpus', [])
    parts, all_ok = [], True
    for r in ranks_of(rows):
        cum = col(rows, f'max_alloc_cum_r{r}')
        alloc = col(rows, f'mem_alloc_r{r}')[10:]
        growth = (cum[-1] - cum[10]) / cum[10] * 100
        drift = (alloc[-1] - alloc[0]) / alloc[0] * 100
        monotone = bool((np.diff(alloc) >= 0).all() and drift > 0.1)
        total = gpus[r]['total_MiB'] if r < len(gpus) else float('nan')
        pct = cum.max() / total * 100 if total == total else float('nan')
        ok = growth < 5 and not monotone and (pct < 90 if pct == pct else True)
        all_ok &= ok
        name = gpus[r]['name'] if r < len(gpus) else f'rank{r}'
        parts.append(f'GPU{r} ({name}): peak {cum.max():.0f} MiB = {pct:.1f} % of VRAM; '
                     f'max-alloc growth after it.10 = {growth:+.2f} %; allocated drift = {drift:+.2f} % '
                     f'({"monotone" if monotone else "not monotone"})')
    parts.append('(the peak also depends on the content of each batch: resolution, number of valid pixels)')
    return (OK if all_ok else KO), '<br>'.join(parts)


def crit_k(summary, log_path):
    stats = (summary or {}).get('dataset_stats')
    if not stats:
        return NA, 'no dataset stats'
    if summary.get('mode') != 'stereo':
        return NA, 'temporal config: not applicable'
    parts, bad_total = [], 0
    for lab, s in sorted(stats.items()):
        bad_total += s['bad']
        parts.append(f'{lab}: {s["bad"]}/{s["n"]} pairs with K_L != K_R (max |dK| = {s["max_diff"]:.3f}; '
                     f'sky = {s["sky_mean"] * 100:.1f} % of pixels)')
    n_log = None
    if os.path.exists(log_path):
        n_log = sum(1 for l in open(log_path, errors='ignore') if 'K_L != K_R' in l)
        parts.append(f'warnings printed in stdout.log (rank 0 workers only): {n_log}')
    return (OK if bad_total == 0 else KO), '<br>'.join(parts)


def crit_time(rows, summary, real_samples, real_epochs):
    t = col(rows, 't_step')
    if len(t) < 5:
        return INFO, 'not enough steps'
    t = t[3:]                                      # drop the first steps (CUDA init, allocator warm-up)
    cli = (summary or {}).get('cli', {})
    world = (summary or {}).get('world_size', 2)
    bs, acc = cli.get('batch_size', 4), cli.get('accum_iter', 4)
    steps_real = real_samples / (bs * acc * world) * real_epochs
    td = col(rows, 't_data')[3:]
    return INFO, (f'per optimizer step ({acc} micro-batches): median {np.median(t):.2f} s, mean {t.mean():.2f} s, '
                  f'p90 {np.percentile(t, 90):.2f} s, waiting for data {td.mean():.2f} s; '
                  f'real run = {steps_real:.0f} steps -> about {np.median(t) * steps_real / 3600:.1f} h '
                  f'(without evaluation / checkpoint time)')


def failure_text(d):
    fs = sorted(glob.glob(str(d / 'failure_rank*.json')))
    # a failure file older than a completed summary.json comes from an earlier attempt in the same folder: ignore it
    sj = d / 'summary.json'
    if sj.exists():
        try:
            if json.load(open(sj)).get('completed'):
                fs = [f for f in fs if os.path.getmtime(f) > os.path.getmtime(sj)]
        except Exception:
            pass
    out = []
    for f in fs:
        j = json.load(open(f))
        out.append(f'rank {j.get("rank")}: phase={j.get("phase")} step={j.get("step")} micro={j.get("micro")} '
                   f'res={j.get("res")} ds={j.get("ds")} -> {str(j.get("error"))[:260]}')
    return out


DEVIATIONS = """\
1. **Iteration = one optimizer step** (`accum_iter` micro-batches of `batch_size`: 8 x 2 in the bs2 runs); 100 steps = 800 micro-batches per GPU.
2. **lr schedule**: linear warmup over 10 steps, then constant 5e-5. The real run uses the croco schedule
   (warmup of 3 epochs = 2250 steps, then cosine to 1e-6): the smoke test never sees a decaying lr.
3. **Dataset sizes are scaled down** to what the run consumes (3200 samples), keeping the 16000/4000/4000 proportions.
   Only the first 3200 shuffled indices of each dataset are visible (epoch seed fixed to 0).
4. **No `visualize_results`, no checkpoint, no tensorboard / wandb**; the evaluation pass exists only in C5
   (5 batches per test set, after 2 warm train steps).
5. **backward / unscale / step are written out explicitly** (same calls as `NativeScalerWithGradNormCount.__call__`)
   to attribute an OOM to forward / backward / optimizer.
6. **C0 (temporal)**: Dynamic Replica is read by `temporal/temporal_dr.py` (subclass of `DynamicReplicaDUSt3R`), because the
   stock loader reads `<loc>/frame_annotations_train.json`, absent here (`data/dr_v2` only has `valid/` with
   `frame_annotations_valid.jgz`); clips use the left camera only.
   Paths adapted to this machine: `data/TartanAir` (no `data/tartanair`), Spring `dset=''` (no `data/spring/train`).
   Temporal Spring keeps the factor-2 depth bug of `get_depth` (the fix lives in `stereo/` only).
7. **Stereo Dynamic Replica has no `z_far`** (as in the previous real command; TartanAir / Spring have `z_far=80`).
8. **Seeds** fixed (`seed + rank`, DataLoader workers seeded by PyTorch from the main seed); CUDA kernels are not
   forced to be deterministic.
9. Model = repo default (`freeze='encoder'`), **no `--pretrained`** (random init), as decided.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='results/smoke_100it')
    ap.add_argument('--real_samples', type=int, default=24000, help='samples per epoch of the real run')
    ap.add_argument('--real_epochs', type=int, default=50)
    a = ap.parse_args()
    root = Path(a.root)

    lines = [f'# Smoke test report ({datetime.now():%Y-%m-%d %H:%M})', '']
    table = ['| config | steps | 1. finite | 2. loss trend | 3. GPU memory | 4. K_L != K_R | 5. time |',
             '|---|---|---|---|---|---|---|']
    details, fails, plumbing, env = [], [], [], None
    for cfg in CONFIGS:
        d = root / cfg
        if not d.exists():
            table.append(f'| {cfg} | not run | | | | | |')
            continue
        summary = json.load(open(d / 'summary.json')) if (d / 'summary.json').exists() else None
        rows = read_rows(d / 'metrics.csv') if (d / 'metrics.csv').exists() else []
        env = env or summary
        crashed = failure_text(d)
        if crashed:
            fails.append((cfg, crashed))
        if not rows:
            table.append(f'| {cfg} | 0 | CRASH | | | | |')
            continue
        n = len(rows)
        res = [crit_finite(rows, summary), crit_loss(rows), crit_memory(rows, summary),
               crit_k(summary, str(d / 'stdout.log')), crit_time(rows, summary, a.real_samples, a.real_epochs)]
        steps_txt = f'{n}' + (' (CRASH)' if crashed else ('' if (summary or {}).get('completed') else ' (incomplete)'))
        table.append(f'| {cfg} | {steps_txt} | ' + ' | '.join(f'**{s}**' if s in (OK, KO) else s for s, _ in res) + ' |')
        details.append(f'\n### {cfg}\n')
        for name, (s, note) in zip(['1. finite', '2. loss trend', '3. memory', '4. K_L != K_R', '5. time'], res):
            details.append(f'- **{name}** [{s}]: {note}')
        if summary and summary.get('logger_errors'):
            plumbing.append(f'- **{cfg}**: `MetricLogger.update(loss=..., **loss_details)` raised {summary["logger_errors"]} '
                            f'time(s): `{summary.get("logger_error_msg")}`')
        if summary and summary.get('eval_logger_errors'):
            plumbing.append(f'- **{cfg}** (eval): `MetricLogger.update` raised {summary["eval_logger_errors"]} time(s): '
                            f'`{summary.get("eval_logger_error_msg")}`')
        ev = d / 'eval_metrics.csv'
        if ev.exists():
            er = read_rows(ev)
            details.append(f'- **evaluation pass**: {len(er)} batches; per test set: ' + '; '.join(
                f'{k}: {sum(1 for r in er if r["dataset"] == k)} batches, loss_r0 mean '
                f'{np.nanmean([float(r["loss_r0"]) for r in er if r["dataset"] == k]):.4g}, peak '
                f'{max(float(r["peak_r0"]) for r in er if r["dataset"] == k):.0f} MiB'
                for k in dict.fromkeys(r['dataset'] for r in er)))

    if env:
        g = '; '.join(f'GPU{i}: {x["name"]} ({x["total_MiB"]:.0f} MiB)' for i, x in enumerate(env.get('gpus', [])))
        lines += [f'torch {env.get("torch")}, world_size={env.get("world_size")}, {g}', '']
    lines += ['## Results (OK / KO only where a threshold was given; i = information, no threshold)', ''] + table + ['']
    lines += ['## Details', ''] + details + ['']
    if plumbing:
        lines += ['## Plumbing errors (would stop a real run)', ''] + plumbing + ['']
    if fails:
        lines += ['## Crashes', '']
        for cfg, txt in fails:
            lines += [f'- **{cfg}**'] + [f'  - {t}' for t in txt]
        lines += ['']
    lines += ['## Differences between the smoke test and the real configuration', '', DEVIATIONS, '']
    concl = root / 'conclusion.md'   # written by hand after step 4; included verbatim when present
    lines += ['## Root causes, proposed fixes with measurements, conclusion', '']
    lines += [concl.read_text() if concl.exists() else
              '_To be completed after step 4 (OOM reproduction on one GPU, K_L / K_R with aug_focal on / off)._', '']
    (root / 'report.md').write_text('\n'.join(lines))
    print(f'wrote {root / "report.md"}')


if __name__ == '__main__':
    main()

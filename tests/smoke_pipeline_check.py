#!/usr/bin/env python
"""
Reads the outputs of tests/smoke_pipeline.sh and writes <base>/report.md.

It REPORTS measured values and compares them with (a) the croco lr formula and (b) the thresholds already validated for
the smoke test (GPU memory growth < 5 %, peak < 90 % of VRAM). It decides nothing else: no other threshold is invented.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics as st


def read(path):
    try:
        with open(path, errors='replace') as f:
            return f.read()
    except OSError:
        return ''


def lr_formula(e, a):
    """croco misc.adjust_learning_rate."""
    if e < a.warmup_epochs:
        return a.lr * e / a.warmup_epochs
    return a.min_lr + (a.lr - a.min_lr) * 0.5 * (
        1. + math.cos(math.pi * (e - a.warmup_epochs) / (a.epochs - a.warmup_epochs)))


def fmt(x, p=4):
    if x is None:
        return 'n/a'
    if isinstance(x, float):
        return ('%.' + str(p) + 'g') % x
    return str(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--epochs', type=int, required=True)
    ap.add_argument('--warmup_epochs', type=float, required=True)
    ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--min_lr', type=float, required=True)
    ap.add_argument('--samples_per_epoch', type=int, required=True)
    ap.add_argument('--eff_batch', type=int, required=True)
    ap.add_argument('--real_samples_per_epoch', type=int, default=24000)
    ap.add_argument('--real_epochs', type=int, default=50)
    ap.add_argument('--test_samples', type=int, default=None, help='samples evaluated per epoch in the mini run (all test sets)')
    ap.add_argument('--real_test_samples', type=int, default=None, help='samples evaluated per epoch in the real run')
    a = ap.parse_args()
    run = os.path.join(a.base, 'run')
    out = []
    P = out.append
    steps = a.samples_per_epoch // a.eff_batch
    P('# Pipeline smoke test report\n')
    P(f'Folder: `{a.base}` | epochs={a.epochs} | warmup_epochs={a.warmup_epochs:g} | {a.samples_per_epoch} samples/epoch '
      f'= {steps} optimizer steps/epoch (effective batch {a.eff_batch})\n')
    P('Phase A: ' + read(os.path.join(a.base, 'phaseA.killed')).strip())
    P('Phase B: ' + read(os.path.join(a.base, 'phaseB.exit')).strip() + '\n')

    # ---------------------------------------------------------------- log.txt (one json line per epoch)
    rows, bad = [], 0
    for line in read(os.path.join(run, 'log.txt')).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            bad += 1
    P('## 1. log.txt (one line per finished epoch)\n')
    if not rows:
        P('log.txt missing or empty: nothing to analyse.\n')
    else:
        keys = sorted({k for r in rows for k in r})
        P('Keys found: ' + ', '.join(f'`{k}`' for k in keys) + (f' ({bad} unreadable lines)' if bad else '') + '\n')
        ep_seq = [r.get('epoch') for r in rows]
        dup = sorted({e for e in ep_seq if ep_seq.count(e) > 1})
        gaps = [(x, y) for x, y in zip(ep_seq, ep_seq[1:]) if isinstance(x, int) and isinstance(y, int) and y != x + 1]
        P(f'Epoch sequence in log.txt: {ep_seq}')
        P(f'- repeated epochs: {dup if dup else "none"}')
        P(f'- gaps in the sequence: {gaps if gaps else "none"}\n')
        test_keys = [k for k in keys if k.startswith('test_')]
        head = ['log row (epoch)', 'train_loss', 'train_lr (observed)', 'lr formula, mean over the epoch just trained',
                'lr formula, last step of that epoch', 'ratio observed / formula mean'] + test_keys
        P('Each log row holds the training statistics of the PREVIOUS epoch (train_one_epoch runs after the row of its own '
          'epoch is written), so the formula is evaluated for epoch-1.\n')
        P('| ' + ' | '.join(head) + ' |')
        P('|' + '---|' * len(head))
        for r in rows:
            e = r.get('epoch')
            mean_lr = last_lr = ratio = None
            if isinstance(e, int) and e >= 1 and r.get('train_lr') is not None:
                vals = [lr_formula(e - 1 + k / steps, a) for k in range(steps)]
                mean_lr, last_lr = sum(vals) / len(vals), vals[-1]
                if mean_lr:
                    ratio = r['train_lr'] / mean_lr
            P('| ' + ' | '.join([fmt(e), fmt(r.get('train_loss')), fmt(r.get('train_lr'), 6), fmt(mean_lr, 6),
                                 fmt(last_lr, 6), fmt(ratio, 6)] + [fmt(r.get(k)) for k in test_keys]) + ' |')
        nonfinite = [(r.get('epoch'), k) for r in rows for k, v in r.items()
                     if isinstance(v, float) and not math.isfinite(v)]
        P(f'\nNon-finite values in log.txt: {nonfinite if nonfinite else "none"}\n')

    # ---------------------------------------------------------------- stdout logs
    A, B = read(os.path.join(a.base, 'phaseA.log')), read(os.path.join(a.base, 'phaseB.log'))
    P('## 2. Resume\n')
    for name, txt in (('A', A), ('B', B)):
        heads = []
        for m in re.finditer(r'\] Epoch: \[(\d+)\]', txt):   # training headers (not 'Test Epoch')
            if int(m.group(1)) not in heads:
                heads.append(int(m.group(1)))
        P(f'- phase {name}: epoch headers seen in order: {heads}')
    resume_lines = [l.strip() for l in B.splitlines() if re.search(r'resum|Resum|Loading model|loaded', l)][:8]
    P('- lines of phase B that mention resume / loading (verbatim, first 8):')
    for l in resume_lines or ['(none found)']:
        P(f'  - `{l[:200]}`')
    P('')
    P('## 3. Errors and warnings in the stdout logs\n')
    bad_re = re.compile(r'(?i)loss is|\bnan\b|\binf\b')         # compiled outside the f-string (Python 3.11)
    k_re = re.compile(r'K_L|K_left|K_right|K_R')
    for name, txt in (('A', A), ('B', B)):
        bad_lines = [l.strip() for l in txt.splitlines() if bad_re.search(l)]
        n_k = len(k_re.findall(txt))
        P(f'- phase {name}: Traceback={txt.count("Traceback")}, "Loss is"/nan/inf lines={len(bad_lines)}, '
          f'K_left!=K_right style lines={n_k}, CUDA out of memory={txt.count("out of memory")}')
        for l in bad_lines[:6]:
            P(f'  - `{l[:160]}`')
        tb = txt.find('Traceback')
        if tb >= 0:
            P('  - first traceback (last 12 lines of the 25 first):')
            for l in txt[tb:].splitlines()[:25][-12:]:
                P(f'    `{l[:160]}`')
    P('')

    # ---------------------------------------------------------------- checkpoints
    P('## 4. Checkpoints\n')
    files = sorted(glob.glob(os.path.join(run, '*.pth')))
    sizes = {}
    import zipfile
    P('| file | size (GiB) | complete zip archive (end of file readable) |')
    P('|---|---|---|')
    for f in files:
        sizes[f] = os.path.getsize(f) / 2 ** 30
        P(f'| {os.path.basename(f)} | {sizes[f]:.2f} | {"yes" if zipfile.is_zipfile(f) else "NO (truncated?)"} |')
    if not files:
        P('| (no .pth file) | | |')
    last = os.path.join(run, 'checkpoint-last.pth')
    if os.path.isfile(last):
        try:
            import torch
            ck = torch.load(last, map_location='cpu', weights_only=False)
            P(f'\ncheckpoint-last.pth: keys={list(ck.keys())}, epoch={ck.get("epoch")}')
            bad_t = tot = 0
            for k, v in ck.get('model', {}).items():
                if hasattr(v, 'is_floating_point') and v.is_floating_point():
                    tot += 1
                    if not bool(torch.isfinite(v).all()):
                        bad_t += 1
            P(f'floating-point tensors in the model state: {tot}, with NaN/inf: {bad_t}')
        except Exception as e:  # noqa
            P(f'\ncheckpoint-last.pth could not be loaded: {type(e).__name__}: {e}')
    try:
        st_ = os.statvfs(run)
        P(f'\nFree disk space here: {st_.f_bavail * st_.f_frsize / 2 ** 30:.1f} GiB (a value close to 0 means a write can fail)')
    except OSError:
        pass
    if sizes:
        big = max(sizes.values())
        P(f'Upper bound of the real run, ASSUMING one permanent file per keep_freq=5 epochs plus checkpoint-last and a '
          f'best checkpoint (assumption, to be compared with the file list above): '
          f'{(a.real_epochs // 5 + 2) * big:.0f} GiB\n')

    # ---------------------------------------------------------------- GPU memory
    P('## 5. GPU memory (nvidia-smi: allocated + PyTorch cache + CUDA context)\n')
    P('NOT comparable with the 90 % threshold validated on the 100-step smoke test, which was measured on torch max_memory_allocated; '
      'the 5 % growth criterion is the same quantity here (relative change of the busy-sample median).\n')
    per = {}
    for line in read(os.path.join(a.base, 'gpu.csv')).splitlines():
        p = [x.strip() for x in line.split(',')]
        if len(p) == 4:
            try:
                per.setdefault(int(p[1]), []).append((float(p[2]), float(p[3])))
            except ValueError:
                pass
    if not per:
        P('gpu.csv missing or empty.\n')
    for g, v in sorted(per.items()):
        used = [x[0] for x in v if x[0] > 2000]            # ignore idle samples (between phases)
        tot = v[0][1]
        if len(used) < 8:
            P(f'- GPU {g}: not enough busy samples ({len(used)})')
            continue
        q = max(1, len(used) // 4)
        first, lastq = st.median(used[:q]), st.median(used[-q:])
        P(f'- GPU {g}: peak {max(used):.0f} MiB = {100 * max(used) / tot:.1f} % of {tot:.0f} MiB; median of the first '
          f'quarter of busy samples {first:.0f} MiB, of the last quarter {lastq:.0f} MiB '
          f'(growth {100 * (lastq - first) / first:+.1f} %)')
    P('')

    # ---------------------------------------------------------------- timing
    P('## 6. Time\n')
    tot_re = re.compile(r'Epoch: \[(\d+)\]\s+Total time: (\d+):(\d+):(\d+) \(([\d.]+) s / it\)')
    for name, txt in (('A', A), ('B', B)):
        for line in txt.splitlines():
            m = tot_re.search(line)
            if not m:
                continue
            e, h, mi, sec_, per_it = m.groups()
            sec = int(h) * 3600 + int(mi) * 60 + int(sec_)
            if 'Test' in line:       # evaluation pass (header "Test Epoch: [n]"), NOT training time
                msg = f'- phase {name}, EVALUATION after epoch {e}: {sec} s ({per_it} s per batch) [{line.strip()[:80]}]'
                if a.test_samples and a.real_test_samples:
                    msg += (f'; linear scaling from {a.test_samples} to {a.real_test_samples} samples: '
                            f'~{sec * a.real_test_samples / a.test_samples:.0f} s per epoch (start-up cost included in the '
                            f'measure, so this over-estimates)')
                P(msg)
            else:
                P(f'- phase {name}, epoch {e}: train time {sec} s ({per_it} s per micro-batch)')
                if name == 'B' or int(e) == 0:
                    est = sec * a.real_samples_per_epoch / a.samples_per_epoch * a.real_epochs / 3600
                    P(f'  - linear extrapolation of the TRAIN time only to {a.real_epochs} real epochs of '
                      f'{a.real_samples_per_epoch} samples: {est:.0f} h (evaluation time not included)')
    P('')
    path = os.path.join(a.base, 'report.md')
    with open(path, 'w') as f:
        f.write('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()

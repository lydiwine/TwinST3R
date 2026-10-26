#!/usr/bin/env python
"""
End-to-end smoke test (N optimizer steps per config) for MonST3R temporal / stereo training.

* Never modifies dust3r/. Reuses the repo functions as they are:
  training.load_model, training.build_dataset, loss_of_one_batch, misc.get_parameter_groups,
  NativeScaler (same AdamW, same GradScaler, same DDP wrapping as a real run).
* The training loop is a copy of dust3r.training.train_one_epoch, with these deliberate differences
  (they are listed in results/smoke_100it/report.md):
    - one "iteration" = one OPTIMIZER step (= accum_iter micro-batches), N steps in total
    - lr schedule: linear warmup over --warmup_steps, then constant --lr (not the croco cosine schedule)
    - no visualize_results(), no checkpoint saving, no wandb / tensorboard
    - backward / unscale / step are written out explicitly (same calls as NativeScalerWithGradNormCount.__call__)
      so that an OOM can be attributed to forward / backward / optimizer
* One CSV row per optimizer step: results/smoke_100it/<config>/metrics.csv
  (per-rank columns end with _r0, _r1: rank r runs on the r-th visible GPU).
  Memory columns (MiB): mem_alloc = memory_allocated after the step; max_alloc_step = peak of the step;
  max_alloc_cum = peak since the start; peak_fwd / peak_bwd / peak_opt = peak reached after the forward / backward /
  optimizer phase. The peak counter is reset at the start of each micro-batch, so these three are CUMULATIVE
  within a micro-batch (peak_bwd >= peak_fwd): the phase that raises the peak is where the value jumps.

Usage (from the repo root; one torchrun per config so that GPU memory is isolated):
    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29610 \
        tests/smoke_100it.py --config C4
    # quick plumbing check (2 steps):  ... tests/smoke_100it.py --config C1 --steps 2 --tag dry
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------------------
# Configs (same strings as the real runs; sizes are scaled down to what the smoke test consumes)
# --------------------------------------------------------------------------------------
# (512, 384) is the worst case for memory; the list is the one used in the real runs
RES_DEFAULT = "[(512, 288), (512, 384), (512, 336)]"

TRAIN_CRIT = {
    'stereo': "ConfLoss(StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis'), alpha=0.2)",
    'temporal': "ConfLoss(Regr3D(L21, norm_mode='avg_dis'), alpha=0.2)",
}
TEST_CRIT = {
    'stereo': "StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis')",
    'temporal': "Regr3D_ScaleShiftInv(L21, gt_scale=True)",
}

# relative weights of the real runs (16000 / 4000 / 4000 samples per epoch)
WEIGHTS = {'tartanair': 16000, 'spring': 4000, 'dr': 4000}

CONFIGS = {
    'C0': dict(mode='temporal', ds=['tartanair', 'spring', 'dr']),   # DR via temporal/temporal_dr.py (reads dr_v2/valid)
    'C1': dict(mode='stereo', ds=['dr']),
    'C2': dict(mode='stereo', ds=['tartanair']),
    'C3': dict(mode='stereo', ds=['spring']),
    'C4': dict(mode='stereo', ds=['tartanair', 'spring', 'dr']),
    'C5': dict(mode='stereo', ds=['tartanair', 'spring', 'dr']),   # a few warm train steps, then the evaluation pass
}

# evaluation sets of C5 (one resolution each, as in the real test_dataset strings)
EVAL_SETS = [
    ('sintel_stereo', "200 @ StereoSintelDUSt3R(dset='clean', z_far=80, dataset_location='data/sintel_stereo/training', "
                      "resolution=[(512, 288)])"),
    ('kitti_stereo', "200 @ StereoKittiDUSt3R(baseline=0.54, dataset_location='/datasets/kitti_stereo_2015/training', "
                     "resolution=[(512, 160)])"),
]

MiB = 1024.0 ** 2


def mib(x):
    return round(x / MiB, 1)


def ds_string(mode, name, n, res):
    """Dataset expression for dust3r.datasets.get_data_loader, 'n @ Class(...)'."""
    if mode == 'stereo':
        c = f"aug_crop=16, resolution={res}, transform=ColorJitter, aug_focal=0.9"
        table = {
            'tartanair': f"{n} @ StereoTartanAirDUSt3R(dset='Hard', z_far=80, dataset_location='data/TartanAir', {c})",
            'spring': f"{n} @ StereoSpringDUSt3R(dset='', z_far=80, dataset_location='data/spring', {c})",
            # NOTE: no z_far here, exactly like the previous real command (TartanAir / Spring have z_far=80)
            'dr': f"{n} @ StereoDynamicReplicaDUSt3R(dataset_location='data/dr_v2', dset='valid', {c})",
        }
    else:
        # temporal parameters of the reference command (S=2, strides, dist_type). Data paths adapted to this
        # machine: data/TartanAir (data/tartanair does not exist) and Spring with dset='' (no data/spring/train).
        c = (f"S=2, aug_crop=16, resolution={res}, transform=ColorJitter, "
             f"strides=[1,2,3,4,5,6,7,8,9], dist_type='linear_1_2', aug_focal=0.9")
        table = {
            'tartanair': f"{n} @ TarTanAirDUSt3R(dset='Hard', z_far=80, dataset_location='data/TartanAir', {c})",
            'spring': f"{n} @ SpringDUSt3R(dset='', z_far=80, dataset_location='data/spring', {c})",
            # indoor scenes: no z_far (and no sky mask); loader defined in temporal/temporal_dr.py
            'dr': f"{n} @ DynamicReplicaTemporalValid(dataset_location='data/dr_v2', dset='valid', {c})",
        }
    return table[name]


def allocate(total, weights):
    """Split `total` samples proportionally to `weights` (largest remainder), every part >= 1."""
    s = float(sum(weights))
    raw = [total * w / s for w in weights]
    sizes = [int(math.floor(x)) for x in raw]
    order = sorted(range(len(raw)), key=lambda i: raw[i] - sizes[i], reverse=True)
    for i in order[:total - sum(sizes)]:
        sizes[i] += 1
    return [max(1, x) for x in sizes]


def build_train_string(cfg_name, n_total, res):
    cfg = CONFIGS[cfg_name]
    names = cfg['ds']
    sizes = allocate(n_total, [WEIGHTS[n] for n in names])
    return ' + '.join(ds_string(cfg['mode'], n, s, res) for n, s in zip(names, sizes)), dict(zip(names, sizes))


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
class CsvLog:
    """Append-only CSV, flushed at every row (partial results survive a crash)."""

    def __init__(self, path):
        self.path, self.f, self.w = Path(path), None, None

    def write(self, row):
        if self.f is None:
            self.f = open(self.path, 'w', newline='')
            self.w = csv.DictWriter(self.f, fieldnames=list(row.keys()))
            self.w.writeheader()
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        if self.f is not None:
            self.f.close()


def gather(obj):
    """all_gather_object that also works in a single process."""
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return [obj]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def sync_flag(flag):
    """True on every rank if the flag is True on any rank (used to stop all ranks together)."""
    import torch
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()):
        return bool(flag)
    t = torch.tensor([1 if flag else 0], device='cuda')
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def new_stats():
    return dict(n=0, bad=0, max_diff=0.0, sky_sum=0.0)


def update_stats(stats, batch, stereo):
    """Per-dataset counters computed on the CPU batch BEFORE loss_of_one_batch moves it to the GPU.
    K_L != K_R uses exactly the test of stereo_base.py: np.allclose(KL, KR, atol=1e-3)."""
    labels = list(batch[0]['dataset'])
    if not stereo:
        for lab in labels:
            stats.setdefault(lab, new_stats())['n'] += 1
        return
    K1, K2 = batch[0]['camera_intrinsics'], batch[1]['camera_intrinsics']
    diff = (K1 - K2).abs()
    ok = (diff <= 1e-3 + 1e-5 * K2.abs()).flatten(1).all(dim=1)
    maxd = diff.flatten(1).max(dim=1).values
    sky = batch[0].get('sky_mask')
    sky_frac = sky.float().flatten(1).mean(dim=1) if sky is not None else None
    for i, lab in enumerate(labels):
        s = stats.setdefault(lab, new_stats())
        s['n'] += 1
        s['bad'] += int(not bool(ok[i]))
        s['max_diff'] = max(s['max_diff'], float(maxd[i]))
        if sky_frac is not None:
            s['sky_sum'] += float(sky_frac[i])


def res_of(batch):
    h, w = batch[0]['img'].shape[-2:]
    return f'{w}x{h}'


def parse_cli():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, choices=sorted(CONFIGS))
    p.add_argument('--steps', type=int, default=100, help='optimizer steps (each = accum_iter micro-batches)')
    p.add_argument('--warm_steps', type=int, default=2, help='C5 only: train steps before the evaluation pass')
    p.add_argument('--eval_batches', type=int, default=5, help='C5 only: batches per test dataset')
    p.add_argument('--batch_size', type=int, default=4)
    p.add_argument('--accum_iter', type=int, default=4)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--warmup_steps', type=int, default=10)
    p.add_argument('--amp', type=int, default=0, choices=[0, 1])
    p.add_argument('--only_res', default=None, help="restrict the train resolutions, e.g. 512x384")
    p.add_argument('--model', default=None, help='override the default --model string of the repo')
    p.add_argument('--out_root', default='results/smoke_100it')
    p.add_argument('--tag', default='', help='suffix of the output dir (e.g. bs2_acc8)')
    return p.parse_args()


# --------------------------------------------------------------------------------------
# Evaluation pass (C5): same calls as dust3r.training.test_one_epoch, limited to a few batches
# --------------------------------------------------------------------------------------
def run_eval(model, criterion, args, device, out_dir, n_batches, state):
    import torch
    import dust3r.training as training
    import croco.utils.misc as misc
    from dust3r.inference import loss_of_one_batch
    from stereo.utils import dataset_mode

    log = CsvLog(Path(out_dir) / 'eval_metrics.csv') if misc.get_rank() == 0 else None
    model.eval()
    logger_errors, logger_msg = 0, None
    metric_logger = misc.MetricLogger(delimiter='  ')
    with torch.no_grad():
        for name, ds in EVAL_SETS:
            state.update(phase='eval:build:' + name, step=-1, micro=-1)
            loader = training.build_dataset(ds, args.batch_size, args.num_workers, test=True)
            assert dataset_mode(loader.dataset, name) is True, f'{name}: not a stereo dataset'
            # same as test_one_epoch
            if hasattr(loader, 'dataset') and hasattr(loader.dataset, 'set_epoch'):
                loader.dataset.set_epoch(0)
            if hasattr(loader, 'sampler') and hasattr(loader.sampler, 'set_epoch'):
                loader.sampler.set_epoch(0)
            for idx, batch in enumerate(loader):
                if idx >= n_batches:
                    break
                state.update(phase='eval:forward+loss', res=res_of(batch), ds=name, micro=idx)
                torch.cuda.reset_peak_memory_stats(device)
                t0 = time.time()
                result = loss_of_one_batch(batch, model, criterion, device, symmetrize_batch=True,
                                           use_amp=bool(args.amp))
                loss_value, details = result['loss']
                torch.cuda.synchronize(device)
                loss_f = float(loss_value)
                try:
                    metric_logger.update(loss=loss_f, **details)   # same call as test_one_epoch
                except Exception as e:  # noqa
                    logger_errors += 1
                    logger_msg = logger_msg or f'{type(e).__name__}: {e}'
                local = dict(loss=loss_f, t=round(time.time() - t0, 3), res=state['res'],
                             peak=mib(torch.cuda.max_memory_allocated(device)))
                g = gather(local)
                if log is not None:
                    row = dict(dataset=name, batch=idx)
                    for r, x in enumerate(g):
                        for k, v in x.items():
                            row[f'{k}_r{r}'] = v
                    log.write(row)
                del result, batch
            del loader
    if log is not None:
        log.close()
    return dict(eval_logger_errors=logger_errors, eval_logger_error_msg=logger_msg)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    cli = parse_cli()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    import torch
    import torch.backends.cudnn as cudnn
    import launch_stereo  # noqa: F401  registers the stereo datasets / losses (its __main__ block is not run)
    # register the temporal Dynamic Replica loader so that eval() of the dataset strings finds it
    import dust3r.datasets as dust3r_datasets
    from temporal.temporal_dr import DynamicReplicaTemporalValid   # repo root is already in sys.path
    dust3r_datasets.DynamicReplicaTemporalValid = DynamicReplicaTemporalValid  # visible to eval() of dataset strings
    import dust3r.training as training
    import croco.utils.misc as misc
    from croco.utils.misc import NativeScalerWithGradNormCount as NativeScaler
    from dust3r.inference import loss_of_one_batch
    from stereo.utils import dataset_mode

    cfg = CONFIGS[cli.config]
    stereo = cfg['mode'] == 'stereo'
    res = RES_DEFAULT if cli.only_res is None else '[(%s, %s)]' % tuple(cli.only_res.split('x'))
    n_steps = cli.warm_steps if cli.config == 'C5' else cli.steps
    out_dir = Path(cli.out_root) / (cli.config + (f'_{cli.tag}' if cli.tag else ''))
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- args: built with the repo's own parser so that every default is the real one -------------------------
    argv = ['--mode=train', f'--train_criterion={TRAIN_CRIT[cfg["mode"]]}', f'--test_criterion={TEST_CRIT[cfg["mode"]]}',
            f'--lr={cli.lr}', '--min_lr=1e-06', '--warmup_epochs=3', '--epochs=50',
            f'--batch_size={cli.batch_size}', f'--accum_iter={cli.accum_iter}', f'--num_workers={cli.num_workers}',
            f'--seed={cli.seed}', f'--amp={cli.amp}', f'--output_dir={out_dir}']
    if cli.model:
        argv.append(f'--model={cli.model}')
    args = training.get_args_parser().parse_args(argv)
    misc.init_distributed_mode(args)
    rank, world = misc.get_rank(), misc.get_world_size()
    device = torch.device('cuda')

    n_total = n_steps * cli.accum_iter * cli.batch_size * world       # samples consumed by the whole run
    train_ds, sizes = build_train_string(cli.config, n_total, res)
    args.train_dataset = train_ds
    print(f'[smoke] config={cli.config} mode={cfg["mode"]} steps={n_steps} world={world} sizes={sizes}')
    print(f'[smoke] train_dataset = {train_ds}')

    # exclusive modes, no cross-consistency term in stereo
    if stereo:
        assert 'CrossConsistency' not in args.train_criterion and 'Stereo' in args.train_criterion
    else:
        assert 'Stereo' not in args.train_criterion

    # ---- seeds (same convention as training.train) -------------------------------------------------------------
    seed = args.seed + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = args.cudnn_benchmark

    state = dict(phase='init', step=-1, micro=-1, res='', ds='')
    stats = {}
    summary = dict(config=cli.config, mode=cfg['mode'], cli=vars(cli), argv=sys.argv, world_size=world,
                   torch=torch.__version__, train_dataset=train_ds, sizes=sizes, completed=False,
                   train_criterion=args.train_criterion, test_criterion=args.test_criterion,
                   gpus=[dict(name=torch.cuda.get_device_properties(i).name,
                              total_MiB=mib(torch.cuda.get_device_properties(i).total_memory))
                         for i in range(torch.cuda.device_count())])
    log = CsvLog(out_dir / 'metrics.csv') if rank == 0 else None
    t_run0 = time.time()
    logger_errors, logger_msg, skipped_steps = 0, None, 0
    cum_max, stop_reason, steps_done = 0, None, 0

    try:
        # ---- model / data / optimizer: exactly what training.train does ----------------------------------------
        state['phase'] = 'build:model'
        model, model_without_ddp = training.load_model(args, device)      # no --pretrained: random init, freeze='encoder'
        summary['trainable_M'] = round(sum(p.numel() for p in model_without_ddp.parameters() if p.requires_grad) / 1e6, 1)
        summary['frozen_M'] = round(sum(p.numel() for p in model_without_ddp.parameters() if not p.requires_grad) / 1e6, 1)
        train_criterion = eval(args.train_criterion, vars(training)).to(device)
        test_criterion = eval(args.test_criterion, vars(training)).to(device)

        state['phase'] = 'build:data'
        loader = training.build_dataset(train_ds, args.batch_size, args.num_workers, test=False)
        assert dataset_mode(loader.dataset, 'train') == stereo, 'dataset mode does not match the config'
        if hasattr(loader, 'dataset') and hasattr(loader.dataset, 'set_epoch'):
            loader.dataset.set_epoch(0)
        if hasattr(loader, 'sampler') and hasattr(loader.sampler, 'set_epoch'):
            loader.sampler.set_epoch(0)

        param_groups = misc.get_parameter_groups(model_without_ddp, args.weight_decay)
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
        loss_scaler = NativeScaler()
        scaler = loss_scaler._scaler
        metric_logger = misc.MetricLogger(delimiter='  ')

        model.train(True)
        optimizer.zero_grad()
        it = iter(loader)
        batch_result = None          # kept alive between iterations, like in train_one_epoch

        for step in range(n_steps):
            state.update(step=step, micro=-1)
            lr = args.lr * min(1.0, (step + 1) / max(1, cli.warmup_steps))
            for g in optimizer.param_groups:
                g['lr'] = lr * g.get('lr_scale', 1.0)

            t_step0, t_data = time.time(), 0.0
            step_losses, res_list, ds_cnt = [], [], Counter()
            peak = dict(fwd=0, bwd=0, opt=0)
            scale_before = scaler.get_scale()
            norm_val, updated = float('nan'), False
            details_acc = defaultdict(list)

            for k in range(cli.accum_iter):
                state['micro'] = k
                t0 = time.time()
                try:
                    batch = next(it)
                except StopIteration:
                    stop_reason = 'data exhausted'
                    break
                t_data += time.time() - t0
                res_list.append(res_of(batch))
                ds_cnt.update(batch[0]['dataset'])
                state.update(res=res_list[-1], ds=','.join(sorted(set(batch[0]['dataset']))))
                update_stats(stats, batch, stereo)

                torch.cuda.reset_peak_memory_stats(device)
                state['phase'] = 'forward+loss'
                batch_result = loss_of_one_batch(batch, model, train_criterion, device,
                                                 symmetrize_batch=True, use_amp=bool(args.amp))
                loss, loss_details = batch_result['loss']
                loss_value = float(loss)
                peak['fwd'] = max(peak['fwd'], torch.cuda.max_memory_allocated(device))

                # same stop condition on every rank (a rank that exits alone would hang the others)
                if sync_flag(not math.isfinite(loss_value)):
                    stop_reason = 'non-finite loss'
                    break

                # same call as train_one_epoch. It is wrapped only to REPORT a failure instead of dying.
                try:
                    metric_logger.update(loss=loss_value, **loss_details)
                except Exception as e:  # noqa
                    logger_errors += 1
                    logger_msg = logger_msg or f'{type(e).__name__}: {e}'
                for kk, vv in loss_details.items():
                    if isinstance(vv, (int, float)):
                        details_acc[kk].append(float(vv))
                step_losses.append(loss_value)

                state['phase'] = 'backward'
                loss = loss / cli.accum_iter
                scaler.scale(loss).backward()
                peak['bwd'] = max(peak['bwd'], torch.cuda.max_memory_allocated(device))

                if (k + 1) == cli.accum_iter:
                    state['phase'] = 'optimizer'
                    scaler.unscale_(optimizer)
                    norm_val = float(misc.get_grad_norm_(model.parameters()))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    updated = True
                    peak['opt'] = max(peak['opt'], torch.cuda.max_memory_allocated(device))
                del loss
                del batch

            if not step_losses:
                break
            torch.cuda.synchronize(device)
            t_step = time.time() - t_step0
            scale_after = scaler.get_scale()
            skipped = int(updated and scale_after < scale_before)      # GradScaler skipped the step (inf/nan grads)
            skipped_steps += skipped
            step_max = max(peak.values())
            cum_max = max(cum_max, step_max)
            local = dict(loss=float(np.mean(step_losses)), t_step=round(t_step, 3), t_data=round(t_data, 3),
                         mem_alloc=mib(torch.cuda.memory_allocated(device)), max_alloc_step=mib(step_max),
                         max_alloc_cum=mib(cum_max), reserved=mib(torch.cuda.memory_reserved(device)),
                         peak_fwd=mib(peak['fwd']), peak_bwd=mib(peak['bwd']), peak_opt=mib(peak['opt']),
                         res=' '.join(res_list), ds=' '.join(f'{a}:{b}' for a, b in sorted(ds_cnt.items())),
                         details={a: float(np.mean(b)) for a, b in details_acc.items()})
            gathered = gather(local)
            steps_done = step + 1
            if log is not None:
                row = dict(step=step, lr=lr, loss=float(np.mean([x['loss'] for x in gathered])),
                           grad_norm=norm_val, updated=int(updated), scale_before=scale_before,
                           scale_after=scale_after, step_skipped=skipped,
                           t_step=max(x['t_step'] for x in gathered), t_data=max(x['t_data'] for x in gathered),
                           logger_errors=logger_errors, details_r0=json.dumps(gathered[0]['details']))
                for r, x in enumerate(gathered):
                    for key, val in x.items():
                        if key != 'details':
                            row[f'{key}_r{r}'] = val
                log.write(row)
                if step % 10 == 0 or step == n_steps - 1:
                    print(f'[smoke] step {step:3d} loss={row["loss"]:.4f} gnorm={norm_val:.3f} lr={lr:.2e} '
                          f't={row["t_step"]:.1f}s peak={[x["max_alloc_step"] for x in gathered]} MiB', force=True)
            if stop_reason:
                break

        if stop_reason is None:
            stop_reason = 'finished'
        summary['completed'] = (stop_reason == 'finished')

        # ---- C5: evaluation pass, after a few train steps so that grads / optimizer states are resident ---------
        if cli.config == 'C5' and summary['completed']:
            del batch_result
            summary.update(run_eval(model, test_criterion, args, device, out_dir, cli.eval_batches, state))
    except BaseException as e:  # noqa  (OOM included): record where it happened, then re-raise
        info = dict(rank=rank, config=cli.config, **state, error=f'{type(e).__name__}: {str(e)[:3000]}',
                    traceback=traceback.format_exc()[-6000:], cli=vars(cli))
        try:
            info.update(mem_allocated_MiB=mib(torch.cuda.memory_allocated(device)),
                        max_allocated_MiB=mib(torch.cuda.max_memory_allocated(device)),
                        reserved_MiB=mib(torch.cuda.memory_reserved(device)),
                        memory_summary=torch.cuda.memory_summary(device, abbreviated=True)[-4000:])
        except Exception:  # noqa
            pass
        (out_dir / f'failure_rank{rank}.json').write_text(json.dumps(info, indent=1, default=str))
        print(f'[smoke] FAILED rank={rank} phase={state["phase"]} step={state["step"]} micro={state["micro"]} '
              f'res={state["res"]} ds={state["ds"]}: {type(e).__name__}', force=True)
        raise
    finally:
        if log is not None:
            log.close()

    # ---- summary (merged over ranks) ---------------------------------------------------------------------------
    merged = defaultdict(new_stats)
    for st in gather(stats):
        for lab, s in st.items():
            m = merged[lab]
            m['n'] += s['n']
            m['bad'] += s['bad']
            m['max_diff'] = max(m['max_diff'], s['max_diff'])
            m['sky_sum'] += s['sky_sum']
    summary.update(dataset_stats={k: dict(v, sky_mean=(v['sky_sum'] / v['n'] if v['n'] else 0.0))
                                  for k, v in merged.items()},
                   steps_done=steps_done, stop_reason=stop_reason, logger_errors=logger_errors,
                   logger_error_msg=logger_msg, skipped_steps=skipped_steps,
                   wall_time_s=round(time.time() - t_run0, 1))
    if rank == 0:
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
        print(f'[smoke] done: {stop_reason}, steps={steps_done}, logger_errors={logger_errors}, '
              f'K_L!=K_R per dataset={ {k: (v["bad"], v["n"]) for k, v in merged.items()} }', force=True)
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
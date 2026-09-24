# stereo/tests/check_head_output_scale_real_data.py
"""
Same architectural sanity check as before, but now sampling across the
FULL set of sequences per dataset (quick=False) with samples drawn at
random over the whole dataset index range, instead of the first N pairs
of a single sequence. This addresses two limitations of the previous run:
  (1) quick=True only loaded one sequence per dataset, so cross-dataset
      comparisons rested on a single scene each;
  (2) even with quick=False, iterating range(N_SAMPLES) would still only
      hit the first sequence in `dataset.pairs`, since pairs are appended
      sequence by sequence in glob-sorted order.
"""
import numpy as np
import torch
from dust3r.model import AsymmetricCroCo3DStereo
from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R

CKPT = 'checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.pth'
N_SAMPLES = 100          # was 20; raise further if you want tighter statistics
SAMPLE_SEED = 0          # fixed seed for reproducible random sampling across runs
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = AsymmetricCroCo3DStereo.from_pretrained(CKPT).to(device).eval()
head1 = model.downstream_head1.dpt.head
head2 = model.downstream_head2.dpt.head
assert isinstance(head1[-1], torch.nn.Conv2d) and head1[-1].out_channels == 4
assert isinstance(head2[-1], torch.nn.Conv2d) and head2[-1].out_channels == 4

raw1, raw2 = {}, {}
head1.register_forward_hook(lambda m, i, o: raw1.__setitem__('out', o.detach()))
head2.register_forward_hook(lambda m, i, o: raw2.__setitem__('out', o.detach()))

# quick=False now: load every available sequence, not just the first one found
DATASETS = {
    'spring': dict(
        cls=StereoSpringDUSt3R,
        kwargs=dict(dataset_location='data/spring', dset='', frame_step=1,
                    quick=False, resolution=(512, 288), aug_crop=16, z_far=80),
    ),
    'tartanair': dict(
        cls=StereoTartanAirDUSt3R,
        kwargs=dict(dataset_location='data/TartanAir', dset='Hard', frame_step=1,
                    quick=False, resolution=(512, 384), aug_crop=16),
    ),
    'dynamic_replica': dict(
        cls=StereoDynamicReplicaDUSt3R,
        kwargs=dict(dataset_location='data/dr_v2', dset='valid', frame_step=1,
                    quick=False, resolution=(512, 288), aug_crop=16, z_far=80),
    ),
}


def run_forward(view_left, view_right):
    v1 = {'img': view_left['img'].unsqueeze(0).to(device),
          'instance': [view_left['instance']],
          'true_shape': torch.as_tensor(view_left['true_shape'])[None].to(device)}
    v2 = {'img': view_right['img'].unsqueeze(0).to(device),
          'instance': [view_right['instance']],
          'true_shape': torch.as_tensor(view_right['true_shape'])[None].to(device)}
    with torch.no_grad():
        pred1, pred2 = model(v1, v2)
    return pred1, pred2


all_results = {}

for name, spec in DATASETS.items():
    print(f'\n=== {name} ===')
    dataset = spec['cls'](**spec['kwargs'])
    total = len(dataset)
    n = min(N_SAMPLES, total)
    if n < N_SAMPLES:
        print(f'  WARNING: only {n} pairs available in total — using {n} instead of {N_SAMPLES}')

    # draw random indices across the WHOLE dataset, not just the first n
    rng = np.random.default_rng(SAMPLE_SEED)
    indices = rng.choice(total, size=n, replace=False)

    stats = {k: [] for k in ('h1_raw', 'h1_post', 'h2_raw', 'h2_post')}
    sequences_seen = set()

    for idx in indices:
        view_left, view_right = dataset[int(idx)]
        sequences_seen.add(view_left['label'])  # track sequence-level coverage
        pred1, pred2 = run_forward(view_left, view_right)

        assert raw1['out'].shape[1] == 4, f"[{idx}] unexpected head1 raw shape: {raw1['out'].shape}"
        n1_raw = raw1['out'][:, 0:3].norm(dim=1)
        n2_raw = raw2['out'][:, 0:3].norm(dim=1)
        n1_post = pred1['pts3d'].norm(dim=-1)
        n2_post = pred2['pts3d_in_other_view'].norm(dim=-1)

        for key, n_ in [('h1_raw', n1_raw), ('h1_post', n1_post),
                        ('h2_raw', n2_raw), ('h2_post', n2_post)]:
            assert torch.isfinite(n_).all(), f'[{name} #{idx}] {key}: NaN/Inf detected'
            stats[key].append((n_.mean().item(), n_.std().item(), n_.min().item(), n_.max().item()))

    all_results[name] = stats
    print(f'  coverage: {n} samples drawn from {total} total pairs, spanning {len(sequences_seen)} distinct sequences')
    print(f"{'name':10s} {'mean(mean)':>12s} {'mean(std)':>12s} {'min':>10s} {'max':>10s}")
    for key, vals in stats.items():
        means, stds = [v[0] for v in vals], [v[1] for v in vals]
        mins, maxs = [v[2] for v in vals], [v[3] for v in vals]
        print(f"{key:10s} {sum(means)/len(means):12.4f} {sum(stds)/len(stds):12.4f} "
              f"{min(mins):10.4f} {max(maxs):10.4f}")
        if all(s < 1e-6 for s in stds):
            print(f"  WARNING: {key}: near-zero spatial std -> possible collapse")
        if max(maxs) - min(mins) < 1e-6:
            print(f"  WARNING: {key}: no variation across samples -> possible saturation")

print('\n=== summary across datasets ===')
for name, stats in all_results.items():
    for key in ('h1_post', 'h2_post'):
        means = [v[0] for v in stats[key]]
        print(f'{name:16s} {key}: mean(mean) = {sum(means)/len(means):.4f}')
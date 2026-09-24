# stereo/tests/check_head_output_scale.py
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from dust3r.model import AsymmetricCroCo3DStereo

CKPT = 'checkpoints/MonST3R_PO-TA-S-W_ViTLarge_BaseDecoder_512_dpt.pth'
H, W = 512, 288
N_SAMPLES = 20

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = AsymmetricCroCo3DStereo.from_pretrained(CKPT).to(device).eval()

head1 = model.downstream_head1.dpt.head
head2 = model.downstream_head2.dpt.head
assert isinstance(head1[-1], torch.nn.Conv2d) and head1[-1].out_channels == 4, \
    f"head1: attendu Conv2d(...,4,1) en dernière couche, trouvé {head1[-1]}"
assert isinstance(head2[-1], torch.nn.Conv2d) and head2[-1].out_channels == 4, \
    f"head2: attendu Conv2d(...,4,1) en dernière couche, trouvé {head2[-1]}"

raw1, raw2 = {}, {}
head1.register_forward_hook(lambda m, i, o: raw1.__setitem__('out', o.detach()))
head2.register_forward_hook(lambda m, i, o: raw2.__setitem__('out', o.detach()))

stats = {k: [] for k in ('h1_raw', 'h1_post', 'h2_raw', 'h2_post')}

for i in range(N_SAMPLES):
    v1 = {
        'img': torch.randn(1, 3, H, W, device=device),
        'instance': ['v1'],   # instance distincte -> is_symmetrized() == False
    }
    v2 = {
        'img': torch.randn(1, 3, H, W, device=device),
        'instance': ['v2'],   # instance distincte -> is_symmetrized() == False
    }
    # true_shape omis : optionnel, défaut = img.shape[-2:] (confirmé dans model.py:_encode_symmetrized)
    with torch.no_grad():
        pred1, pred2 = model(v1, v2)

    assert raw1['out'].shape[1] == 4, f"[{i}] sortie brute head1 inattendue: {raw1['out'].shape}"
    xyz1_raw = raw1['out'][:, 0:3]
    xyz2_raw = raw2['out'][:, 0:3]

    n1_raw, n2_raw = xyz1_raw.norm(dim=1), xyz2_raw.norm(dim=1)
    n1_post = pred1['pts3d'].norm(dim=-1)
    n2_post = pred2['pts3d_in_other_view'].norm(dim=-1)

    for name, n in [('h1_raw', n1_raw), ('h1_post', n1_post),
                    ('h2_raw', n2_raw), ('h2_post', n2_post)]:
        assert torch.isfinite(n).all(), f'[{i}] {name}: NaN/Inf détecté'
        stats[name].append((n.mean().item(), n.std().item(), n.min().item(), n.max().item()))

print(f"{'nom':10s} {'mean(mean)':>12s} {'mean(std)':>12s} {'min':>10s} {'max':>10s}")
for name, vals in stats.items():
    means, stds = [v[0] for v in vals], [v[1] for v in vals]
    mins, maxs = [v[2] for v in vals], [v[3] for v in vals]
    print(f"{name:10s} {sum(means)/len(means):12.4f} {sum(stds)/len(stds):12.4f} "
          f"{min(mins):10.4f} {max(maxs):10.4f}")
    if all(s < 1e-6 for s in stds):
        print(f"  ⚠️  {name}: std spatial quasi nul -> collapse probable")
    if max(maxs) - min(mins) < 1e-6:
        print(f"  ⚠️  {name}: aucune variation entre échantillons -> saturation probable")
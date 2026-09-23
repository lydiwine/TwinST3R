from stereo import register
register()
from stereo.utils import dataset_mode
from stereo.datasets.stereo_spring import StereoSpringDUSt3R
from stereo.datasets.stereo_tartanair import StereoTartanAirDUSt3R
from stereo.datasets.stereo_dynamic_replica import StereoDynamicReplicaDUSt3R
from dust3r.datasets.spring_dataset import SpringDUSt3R   # cas temporel

import random

CASES = [
    ("StereoSpringDUSt3R(dataset_location='/home/lydi/Monst3r/monst3r/data/spring', dset='', quick=True, resolution=(512,288), aug_crop=16, z_far=80)", True),
    ("StereoTartanAirDUSt3R(dataset_location='data/TartanAir', dset='Hard', quick=True, resolution=(512,384), aug_crop=16)", True),
    ("StereoDynamicReplicaDUSt3R(dataset_location='data/dr_v2', dset='valid', quick=True, resolution=(512,288), aug_crop=16, z_far=80)", True),
    ("SpringDUSt3R(dataset_location='data/spring', dset='', quick=True, resolution=(512,288), aug_crop=16, z_far=80)", False),
]

def check(s, expected, n=20):
    ds = eval(s); ds.set_epoch(0)
    for i in random.Random(0).sample(range(len(ds)), n):
        views = ds[i]  # ou ds[(i, 0)] si plusieurs résolutions
        assert all(bool(v.get('is_stereo', False)) is expected for v in views), (s, i)

for s, e in CASES:
    check(s, e)

# le garde-fou doit rejeter un mélange :
try:
    dataset_mode(eval("StereoSpringDUSt3R(dataset_location='data/spring', dset='', quick=True, resolution=(512,288), aug_crop=16, z_far=80) + SpringDUSt3R(dataset_location='data/spring', dset='', quick=True, resolution=(512,288), aug_crop=16, z_far=80)"), 'mix'); raise SystemExit("KO")
except AssertionError:
    print("OK")
#train_stereo.py
from stereo.__init__ import register
from stereo.utils import dataset_mode, batch_is_stereo, iter_leaf_datasets
from dust3r.losses import ConfLoss, L21
from stereo.losses import StereoRegr3D_ScaleShiftInv  # whichever variant: short-circuited in stereo
register()

train_mode = dataset_mode(data_loader_train.dataset, 'train')
for n, dl in data_loader_test.items():
    assert dataset_mode(dl.dataset, n) == train_mode


criterion = ConfLoss(StereoRegr3D_ScaleShiftInv(L21, norm_mode='avg_dis'), alpha=0.2)
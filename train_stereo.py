from stereo.__init__ import register
from stereo.utils import dataset_mode, batch_is_stereo, iter_leaf_datasets

register()

train_mode = dataset_mode(data_loader_train.dataset, 'train')
for n, dl in data_loader_test.items():
    assert dataset_mode(dl.dataset, n) == train_mode

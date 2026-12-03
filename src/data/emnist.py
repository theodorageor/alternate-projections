"""PyTorch port of src/data/emnist.py (projected-bayes).

Consistency note: the original EMNIST class ignores `train` and always loads
the 'digits' TRAINING split, so its "test" set is also drawn from the training
split. Kept as is. (It only matters as an OOD dataset for MNIST/FMNIST models,
which never saw EMNIST.)
"""
import torchvision

from src.data.utils import TorchvisionDigits, get_loader


class EMNIST(TorchvisionDigits):
    tv_class = torchvision.datasets.EMNIST

    def tv_kwargs(self, train: bool) -> dict:
        return {"split": "digits"}          # train flag ignored, as in the original


def get_emnist(batch_size=128, shuffle=False, n_samples_per_class: int = None,
               classes: list = list(range(10)), seed=0, download: bool = True, data_path="./data"):
    kw = dict(classes=classes, seed=seed, download=download, data_path=data_path)
    dataset = EMNIST(train=True, n_samples_per_class=n_samples_per_class, **kw)
    dataset_test = EMNIST(train=False, n_samples_per_class=None, **kw)
    train_loader, valid_loader = get_loader(dataset, split_train_val_ratio=0.9, batch_size=batch_size,
                                            shuffle=shuffle, drop_last=True, seed=seed)
    test_loader = get_loader(dataset_test, batch_size=batch_size, shuffle=shuffle, drop_last=True, seed=seed)
    return train_loader, valid_loader, test_loader

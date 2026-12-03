"""PyTorch port of src/data/kmnist.py (projected-bayes)."""
import torchvision

from src.data.utils import TorchvisionDigits, get_loader


class KMNIST(TorchvisionDigits):
    tv_class = torchvision.datasets.KMNIST


def get_kmnist(batch_size=128, shuffle=False, n_samples_per_class: int = None,
               classes: list = list(range(10)), seed=0, download: bool = True, data_path="./data"):
    kw = dict(classes=classes, seed=seed, download=download, data_path=data_path)
    dataset = KMNIST(train=True, n_samples_per_class=n_samples_per_class, **kw)
    dataset_test = KMNIST(train=False, n_samples_per_class=None, **kw)
    train_loader, valid_loader = get_loader(dataset, split_train_val_ratio=0.9, batch_size=batch_size,
                                            shuffle=shuffle, drop_last=True, seed=seed)
    test_loader = get_loader(dataset_test, batch_size=batch_size, shuffle=shuffle, drop_last=True, seed=seed)
    return train_loader, valid_loader, test_loader

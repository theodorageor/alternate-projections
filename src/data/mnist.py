"""PyTorch port of src/data/mnist.py (projected-bayes)."""
from typing import Literal

import torch
import torch.utils.data as data
import torchvision

from src.data.emnist import EMNIST
from src.data.fmnist import FashionMNIST
from src.data.kmnist import KMNIST
from src.data.utils import (RotationTransform, TorchvisionDigits, collate_fn, get_loader,
                            set_seed)


class MNIST(TorchvisionDigits):
    tv_class = torchvision.datasets.MNIST


def get_mnist(train_batch_size=128, val_batch_size=128, purp: Literal["train", "sample"] = "train",
              n_samples_per_class: int = None, classes: list = list(range(10)), seed=0,
              download: bool = True, data_path="./data", num_workers: int = 4):
    """55,000 training / 5,000 validation images (split with `seed`), plus the test set.

    purp="sample" returns the training set in a fixed (sequential) order, as the
    sampler expects. train_batch_size < 0 puts the whole training set in one batch.
    """
    kw = dict(n_samples_per_class=n_samples_per_class, classes=classes, seed=seed,
              download=download, data_path=data_path)
    train_dataset = MNIST(train=True, **kw)
    val_dataset = MNIST(train=True, **kw)
    test_set = MNIST(train=False, **{**kw, "n_samples_per_class": None})
    # The original always splits [55000, 5000], which fails for a subset
    # (n_samples_per_class). Same split for the full data; a subset is split
    # in the same 11:1 proportion.
    n_val = 5000 if len(train_dataset) == 60000 else len(train_dataset) // 12
    lengths = [len(train_dataset) - n_val, n_val]
    set_seed(seed)
    train_set, _ = torch.utils.data.random_split(train_dataset, lengths)
    set_seed(seed)
    _, val_set = torch.utils.data.random_split(val_dataset, lengths)
    if train_batch_size < 0:
        train_batch_size = len(train_set)
    if purp == "train":
        train_loader = data.DataLoader(train_set, batch_size=train_batch_size, shuffle=True, drop_last=True,
                                       pin_memory=True, num_workers=num_workers, collate_fn=collate_fn)
    elif purp == "sample":
        train_loader = data.DataLoader(train_set, batch_size=train_batch_size, drop_last=True, pin_memory=True,
                                       num_workers=num_workers, collate_fn=collate_fn,
                                       sampler=data.sampler.SequentialSampler(train_set))
    val_loader = data.DataLoader(val_set, batch_size=val_batch_size, shuffle=False, drop_last=False,
                                 num_workers=num_workers, collate_fn=collate_fn)
    test_loader = data.DataLoader(test_set, batch_size=val_batch_size, shuffle=False, drop_last=False,
                                  num_workers=num_workers, collate_fn=collate_fn)
    return train_loader, val_loader, test_loader


def get_rotated_mnist(angle: float = 0, batch_size=128, shuffle=False, n_samples_per_class: int = None,
                      classes: list = list(range(10)), seed=0, download: bool = True, data_path="./data"):
    rotation = torchvision.transforms.Compose([RotationTransform(angle)])
    kw = dict(transform=rotation, classes=classes, seed=seed, download=download, data_path=data_path)
    dataset = MNIST(train=True, n_samples_per_class=n_samples_per_class, **kw)
    dataset_test = MNIST(train=False, n_samples_per_class=None, **kw)
    train_loader, valid_loader = get_loader(dataset, split_train_val_ratio=0.9, batch_size=batch_size,
                                            shuffle=shuffle, drop_last=True, seed=seed)
    test_loader = get_loader(dataset_test, batch_size=batch_size, shuffle=shuffle, drop_last=True, seed=seed)
    return train_loader, valid_loader, test_loader


def get_mnist_ood(id: Literal["MNIST", "FMNIST", "EMNIST", "KMNIST"], batch_size=128, shuffle=False,
                  n_samples_per_class: int = None, classes: list = list(range(10)), seed=0,
                  download: bool = True, data_path="./data"):
    """Loaders for one of the MNIST-family datasets, used for OOD evaluation."""
    cls = {"MNIST": MNIST, "FMNIST": FashionMNIST, "EMNIST": EMNIST, "KMNIST": KMNIST}[id]
    kw = dict(n_samples_per_class=n_samples_per_class, classes=classes, seed=seed,
              download=download, data_path=data_path)
    dataset = cls(train=True, **kw)
    test_set = cls(train=False, **kw)
    train_loader, valid_loader = get_loader(dataset, split_train_val_ratio=0.9, batch_size=batch_size,
                                            shuffle=shuffle, drop_last=True, seed=seed)
    test_loader = get_loader(test_set, split_train_val_ratio=1.0, batch_size=batch_size,
                             shuffle=shuffle, drop_last=True, seed=seed)
    return train_loader, valid_loader, test_loader

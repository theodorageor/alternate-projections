"""PyTorch port of src/data/fmnist.py (projected-bayes)."""
from typing import Literal

import torch
import torch.utils.data as data
import torchvision

from src.data.utils import RotationTransform, TorchvisionDigits, collate_fn, get_loader, set_seed


class FashionMNIST(TorchvisionDigits):
    tv_class = torchvision.datasets.FashionMNIST


def get_fmnist(train_batch_size=128, val_batch_size=128, purp: Literal["train", "sample"] = "train",
               n_samples_per_class: int = None, classes: list = list(range(10)), seed=0,
               download: bool = True, data_path="./data", num_workers: int = 4):
    """Same as get_mnist. As in the original, the FMNIST val/test loaders drop the
    last incomplete batch (MNIST's do not)."""
    kw = dict(n_samples_per_class=n_samples_per_class, classes=classes, seed=seed,
              download=download, data_path=data_path)
    train_dataset = FashionMNIST(train=True, **kw)
    val_dataset = FashionMNIST(train=True, **kw)
    test_set = FashionMNIST(train=False, **{**kw, "n_samples_per_class": None})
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
    val_loader = data.DataLoader(val_set, batch_size=val_batch_size, shuffle=False, drop_last=True,
                                 num_workers=num_workers, collate_fn=collate_fn)
    test_loader = data.DataLoader(test_set, batch_size=val_batch_size, shuffle=False, drop_last=True,
                                  num_workers=num_workers, collate_fn=collate_fn)
    return train_loader, val_loader, test_loader


def get_rotated_fmnist(angle: float = 0, batch_size=128, shuffle=False, n_samples_per_class: int = None,
                       classes: list = list(range(10)), seed=0, download: bool = True, data_path="./data"):
    rotation = torchvision.transforms.Compose([RotationTransform(angle)])
    kw = dict(transform=rotation, classes=classes, seed=seed, download=download, data_path=data_path)
    dataset = FashionMNIST(train=True, n_samples_per_class=n_samples_per_class, **kw)
    dataset_test = FashionMNIST(train=False, n_samples_per_class=None, **kw)
    train_loader, valid_loader = get_loader(dataset, split_train_val_ratio=0.9, batch_size=batch_size,
                                            shuffle=shuffle, drop_last=True, seed=seed)
    test_loader = get_loader(dataset_test, batch_size=batch_size, shuffle=shuffle, drop_last=True, seed=seed)
    return train_loader, valid_loader, test_loader

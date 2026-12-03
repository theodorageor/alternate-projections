"""PyTorch port of the parts of src/data/utils.py used by the MNIST experiments.

Batches are dicts {"image": ..., "label": ...} as in the original, but hold
torch tensors (not numpy arrays). Images are channel-first (B, 1, 28, 28) and
labels are one-hot, as in the original.
"""
import random
from pathlib import Path

import numpy as np
import torch
import torchvision


class RotationTransform:
    """Rotate the given angle."""

    def __init__(self, angle):
        self.angle = angle

    def __call__(self, x):
        return torchvision.transforms.functional.rotate(x, self.angle)


def get_subset_data(data, targets, classes, n_samples_per_class=None, seed=0):
    np.random.seed(seed)
    targets = np.array(targets)
    idxs = []
    for target in classes:
        indices = np.where(targets == target)[0]
        if n_samples_per_class is None:
            idxs.append(indices)
        else:
            if n_samples_per_class > len(indices):
                raise ValueError(f"Class {target} has only {len(indices)} data, "
                                 f"you are asking for {n_samples_per_class}.")
            idxs.append(np.random.choice(indices, n_samples_per_class, replace=False))
    idxs = np.concatenate(idxs).astype(int)
    targets = targets[idxs]
    clas_to_index = {c: i for i, c in enumerate(classes)}
    targets = np.array([clas_to_index[clas.item()] for clas in targets])
    data = data[idxs]
    return data, targets


class TorchvisionDigits(torch.utils.data.Dataset):
    """Shared body of the MNIST / FashionMNIST / KMNIST / EMNIST datasets.

    In the original each dataset file repeats this class; here the per-dataset
    files subclass it and only say which torchvision dataset to load.
    Pixels are scaled to [0, 1] (no normalisation), labels one-hot.
    """
    tv_class = None          # torchvision dataset class, set by subclasses

    def tv_kwargs(self, train: bool) -> dict:
        return {"train": train}

    def __init__(self, train: bool = True, transform=None, n_samples_per_class: int = None,
                 classes: list = list(range(10)), seed: int = 0, download: bool = True,
                 data_path: str = "./data"):
        self.transform = transform
        self.path = Path(data_path)
        self.dataset = self.tv_class(root=self.path, download=download, **self.tv_kwargs(train))
        if len(classes) >= 10 and n_samples_per_class is None:
            self.data, self.targets = self.dataset.data, self.dataset.targets
        else:
            self.data, self.targets = get_subset_data(self.dataset.data, self.dataset.targets, classes,
                                                      n_samples_per_class=n_samples_per_class, seed=seed)
        self.data = torch.as_tensor(self.data).float().unsqueeze(1) / 255.0      # (N, 1, 28, 28)
        self.targets = torch.nn.functional.one_hot(torch.as_tensor(self.targets), len(classes)).float()

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, target

    def __len__(self):
        return len(self.data)


def collate_fn(batch):
    """Stack a list of (image, label) pairs into the original's dict format."""
    data, target = zip(*batch)
    return {"image": torch.stack(data), "label": torch.stack(target)}


def get_loader(dataset, batch_size=128, split_train_val_ratio: float = 1.0, shuffle: bool = False,
               drop_last: bool = True, seed=0, num_workers: int = 4):
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    kw = dict(batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
              drop_last=drop_last, collate_fn=collate_fn)
    if split_train_val_ratio == 1.0:
        return torch.utils.data.DataLoader(dataset, **kw)
    train_size = int(split_train_val_ratio * len(dataset))
    valid_size = len(dataset) - train_size
    dataset_train, dataset_valid = torch.utils.data.random_split(
        dataset, (train_size, valid_size), generator=torch.Generator().manual_seed(0))
    return (torch.utils.data.DataLoader(dataset_train, **kw),
            torch.utils.data.DataLoader(dataset_valid, **kw))


def get_output_dim(dataset_name):
    if dataset_name in ["Sinusoidal", "UCI"]:
        return 1
    elif dataset_name == "CelebA":
        return 6
    elif dataset_name == "CIFAR-100":
        return 100
    return 10


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

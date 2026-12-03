"""PyTorch port of src/data/all_datasets.py (projected-bayes), MNIST family only.

get_dataloaders: MNIST, FMNIST, R-MNIST<angle>, R-FMNIST<angle>, EMNIST, KMNIST.
get_ood_datasets: MNIST-OOD, FMNIST-OOD, R-MNIST, R-FMNIST.
(CIFAR, SVHN, ImageNet and the sinusoidal data are not ported.)
"""
import torch

from src.data.emnist import get_emnist
from src.data.fmnist import get_fmnist, get_rotated_fmnist
from src.data.kmnist import get_kmnist
from src.data.mnist import get_mnist, get_mnist_ood, get_rotated_mnist


def get_dataloaders(dataset_name, n_samples=None, train_batch_size: int = 128, val_batch_size: int = 128,
                    shuffle=True, seed: int = 0, download: bool = True, data_path: str = "./data",
                    purp="train", angle: float = 0, num_workers: int = 4):
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    if dataset_name.startswith("R-MNIST"):
        angle = int(dataset_name.removeprefix("R-MNIST"))
        dataset_name = "R-MNIST"
    elif dataset_name.startswith("R-FMNIST"):
        angle = int(dataset_name.removeprefix("R-FMNIST"))
        dataset_name = "R-FMNIST"

    per_class = int(n_samples / 10) if n_samples is not None else None
    common = dict(n_samples_per_class=per_class, classes=list(range(10)), seed=seed,
                  download=download, data_path=data_path)
    if dataset_name == "MNIST":
        return get_mnist(train_batch_size=train_batch_size, val_batch_size=val_batch_size, purp=purp,
                         num_workers=num_workers, **common)
    if dataset_name == "FMNIST":
        return get_fmnist(train_batch_size=train_batch_size, val_batch_size=val_batch_size, purp=purp,
                          num_workers=num_workers, **common)
    if dataset_name == "R-MNIST":
        return get_rotated_mnist(angle=angle, batch_size=val_batch_size, shuffle=shuffle, **common)
    if dataset_name == "R-FMNIST":
        return get_rotated_fmnist(angle=angle, batch_size=val_batch_size, shuffle=shuffle, **common)
    if dataset_name == "EMNIST":
        return get_emnist(batch_size=val_batch_size, shuffle=shuffle, **common)
    if dataset_name == "KMNIST":
        return get_kmnist(batch_size=val_batch_size, shuffle=shuffle, **common)
    raise ValueError(f"Dataset {dataset_name} is not implemented")


def get_ood_datasets(experiment, ood_batch_size, n_samples, val=False, seed=0, data_path: str = "./data"):
    ood_dict = {}
    if experiment in ["R-MNIST", "R-FMNIST"]:
        for angle in [0, 15, 30, 60, 90, 120, 150, 180]:
            _, val_loader, test_loader = get_dataloaders(experiment + f"{angle}", n_samples=n_samples,
                                                         val_batch_size=ood_batch_size, seed=seed,
                                                         purp="train", angle=angle, data_path=data_path)
            ood_dict[angle] = val_loader if val else test_loader
    elif experiment in ["MNIST-OOD", "FMNIST-OOD"]:
        num_samples_per_class = n_samples // 10
        for id in ["MNIST", "FMNIST", "KMNIST", "EMNIST"]:
            _, val_loader, test_loader = get_mnist_ood(id, ood_batch_size, n_samples_per_class=num_samples_per_class,
                                                       seed=seed, data_path=data_path)
            ood_dict[id] = val_loader if val else test_loader
    else:
        raise ValueError(f"Experiment {experiment} is not implemented")
    return ood_dict

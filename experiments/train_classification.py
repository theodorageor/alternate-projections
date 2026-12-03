"""PyTorch port of experiments/train_classification.py (projected-bayes), LeNet part.

Example (as in the original bash/train_mnist_fmnist.sh):
    python -m experiments.train_classification --model LeNet --dataset MNIST --trainer lenet --run_name MNIST --seed 0
    python -m experiments.train_classification --model LeNet --dataset FMNIST --trainer lenet --n_epochs 1000 --run_name FMNIST --seed 0

Saves ./checkpoints/MNIST/LeNet_MNIST_0_params.pt (path built from
--CHECKPOINT_PATH, --run_name, model, dataset and seed, as in the original).

Kept from the original: the arguments and their defaults, LeNet's optimiser
from configs (AdamW, lr 1e-3, weight decay 1e-3, which the original uses
instead of --optimizer/--lr), gradient clipping 1.0, batch size 128.
Changed: --data_path and --CHECKPOINT_PATH default to local folders instead of
the authors' cluster paths; W&B is optional (--wandb); --device added.
"""
import argparse
import logging
import os

import torch

from src.data.all_datasets import get_dataloaders
from src.data.utils import get_output_dim, set_seed
from src.models import MODELS_DICT
from src.training import TRAINERS, get_model_hyperparams, get_optimizer_hyperparams

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, choices=["MNIST", "FMNIST"], default="MNIST")
parser.add_argument("--data_path", type=str, default="./data", help="root of dataset")
parser.add_argument("--model", type=str, choices=["LeNet"], default="LeNet")
parser.add_argument("--CHECKPOINT_PATH", type=str, default="./checkpoints/", help="Path for checkpointing and logging")
parser.add_argument("--trainer", type=str, choices=["lenet"], default="lenet")
parser.add_argument("--loss_type", type=str, choices=["cross_entropy"], default="cross_entropy")
parser.add_argument("--n_epochs", type=int, default=100)
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--test_batch_size", type=int, default=128)
parser.add_argument("--lr", type=float, default=1e-3, help="(unused for LeNet, as in the original)")
parser.add_argument("--sgd_momentum", type=float, default=0.9)
parser.add_argument("--lr_scheduler", action="store_true", default=False)
parser.add_argument("--clip_delta", type=float, default=1.0)
parser.add_argument("--optimizer", type=str, choices=["SGD", "adam", "rmsprop", "adamw"], default="SGD",
                    help="(unused for LeNet, as in the original)")
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--run_name", default="resnet", help="Fix the save file name.")
parser.add_argument("--early_stopping", default=-1, type=int)
parser.add_argument("--train_samples", default=None, type=int, help="Number of training samples in total.")
parser.add_argument("--num_workers", default=4, type=int)
parser.add_argument("--wandb", action="store_true", default=False, help="log to Weights & Biases")
parser.add_argument("--wandb_project", type=str, default="projected-bayes-torch")
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")


def main(args: dict):
    wandb_logger = None
    if args["wandb"]:
        import wandb
        wandb_logger = wandb.init(project=args["wandb_project"], name=args["run_name"], config=args)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%m/%d/%Y %I:%M:%S %p")

    set_seed(args["seed"])
    n_classes = get_output_dim(args["dataset"])
    print("Device:", args["device"])

    train_loader, val_loader, test_loader = get_dataloaders(
        dataset_name=args["dataset"], train_batch_size=args["batch_size"], val_batch_size=args["batch_size"],
        data_path=args["data_path"], seed=args["seed"], n_samples=args["train_samples"],
        num_workers=args["num_workers"])

    model_hparams = get_model_hyperparams(n_classes, args["model"])
    optimizer_name, optimizer_hparams = get_optimizer_hyperparams(args["model"])
    print("Model Hyperparameters", model_hparams)
    print("Optimizer Hyperparameters", optimizer_hparams)

    batch = next(iter(train_loader))
    print("Batch mean", batch["image"].mean().item())
    print("Batch std", batch["image"].std().item())

    trainer = TRAINERS[args["trainer"]](
        model_name=args["model"], model_class=MODELS_DICT[args["model"]], model_hparams=model_hparams,
        optimizer_name=optimizer_name, optimizer_hparams=optimizer_hparams, args_dict=args,
        wandb_logger=wandb_logger, seed=args["seed"], device=args["device"])
    trainer.train_model(train_loader, val_loader, num_epochs=args["n_epochs"])

    # The original script evaluates the weights from the last epoch. We evaluate the
    # saved best-validation checkpoint instead, since that is what sampling loads.
    trainer.load_model()
    results = {"val": trainer.eval_model(val_loader, eval_type="val_set"),
               "test": trainer.eval_model(test_loader, eval_type="test_set")}
    print(results)
    print(f"Checkpoint: {trainer.save_path}_params.pt")


if __name__ == "__main__":
    args = parser.parse_args()
    main(vars(args))
    print("Finished training")

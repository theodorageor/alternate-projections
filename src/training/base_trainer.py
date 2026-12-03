"""PyTorch port of src/training/base_trainer.py (projected-bayes).

Kept from the original:
  * optimiser chosen by name (adam / adamw / sgd / rmsprop) with its hyperparameters
  * gradient clipping to global norm `clip_delta` (default 1.0; < 0 disables)
  * optional learning-rate schedule (x0.5 at 60% and 85% of training)
  * validation every 2 epochs; the model is saved whenever validation
    accuracy is >= the best so far (so the checkpoint is the best epoch)
  * optional early stopping
  * saved as <CHECKPOINT_PATH>/<run_name, alphanumeric only>/<model>_<dataset>_<seed>_params.pt
    plus a matching _args.json

Changed:
  * Weights & Biases logging is optional (--wandb), off by default.
  * The checkpoint is a .pt file holding the model's state_dict (instead of a
    pickle of Flax parameters). LeNet has no batch statistics, so that field is None.
"""
import json
import logging
import os
from collections import defaultdict

import numpy as np
import torch
from tqdm import tqdm


class TrainerModule:
    def __init__(self, model_name: str, model_class, model_hparams: dict, optimizer_name: str,
                 optimizer_hparams: dict, args_dict: dict, wandb_logger=None, seed=42, device="cpu"):
        self.model_name = model_name
        self.model_hparams = model_hparams
        self.optimizer_name = optimizer_name
        self.optimizer_hparams = dict(optimizer_hparams)
        self.seed = seed
        self.args = args_dict
        self.early_stopping = self.args["early_stopping"]
        self.device = device
        torch.manual_seed(self.args["seed"])
        self.model = model_class(**model_hparams).to(device)
        folder = "".join(x for x in self.args["run_name"] if x.isalnum())
        self.log_dir = os.path.join(self.args["CHECKPOINT_PATH"], folder)
        self.logger = wandb_logger
        self.num_params = sum(p.numel() for p in self.model.parameters())
        logging.info(f"Number of trainable parameters network: {self.num_params}")
        print(f"Number of trainable parameters network: {self.num_params}")

    # -- to be defined by subclasses (LeNet_Trainer) ------------------------
    def calculate_loss(self, batch, train: bool):
        raise NotImplementedError

    # -- optimiser ------------------------------------------------------------
    def init_optimizer(self, num_epochs, num_steps_per_epoch):
        self.n_steps_per_epoch = num_steps_per_epoch
        hp = dict(self.optimizer_hparams)
        lr = hp.pop("lr")
        name = self.optimizer_name.lower()
        params = self.model.parameters()
        if name == "adam":
            self.optimizer = torch.optim.Adam(params, lr=lr)
        elif name == "adamw":
            # optax.adamw and torch AdamW both use decoupled weight decay scaled by lr
            self.optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=hp.get("weight_decay", 1e-4))
        elif name == "sgd":
            # optax.add_decayed_weights before sgd == L2 term added to the gradient
            self.optimizer = torch.optim.SGD(params, lr=lr, momentum=hp.get("momentum", 0.0),
                                             weight_decay=hp.get("weight_decay", 0.0))
        elif name == "rmsprop":
            self.optimizer = torch.optim.RMSprop(params, lr=lr)
        else:
            raise ValueError(f'Unknown optimizer "{name}"')

        self.clip_delta = self.args["clip_delta"]
        logging.info("No gradient clipping" if self.clip_delta < 0
                     else f"Gradient clipping to have max global norm of: {self.clip_delta}")
        self.scheduler = None
        if self.args["lr_scheduler"]:
            total = num_steps_per_epoch * num_epochs
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
                self.optimizer, milestones=[int(total * 0.6), int(total * 0.85)], gamma=0.5)

    # -- training loop ----------------------------------------------------------
    def train_model(self, train_loader, val_loader, num_epochs=200):
        self.init_optimizer(num_epochs, len(train_loader))
        best_eval, best_eval_epoch = 0.0, 0
        for epoch_idx in tqdm(range(1, num_epochs + 1)):
            self.train_epoch(train_loader, epoch=epoch_idx)
            if epoch_idx % 2 == 0:
                eval_acc = self.eval_model(val_loader, epoch_idx)
                print(f"Eval acc: {eval_acc}")
                logging.info(f"Epoch {epoch_idx} eval acc: {eval_acc}")
                if eval_acc >= best_eval:
                    best_eval, best_eval_epoch = eval_acc, epoch_idx
                    self.save_model(step=epoch_idx)
                if self.early_stopping > 0 and epoch_idx - best_eval_epoch > self.early_stopping:
                    logging.info(f"Eval accuracy has not improved in {self.early_stopping} epochs. "
                                 f"Training stopped at best eval accuracy {best_eval} at epoch {best_eval_epoch}")
                    break

    def train_epoch(self, train_loader, epoch):
        self.model.train()
        accs = []
        for i, batch in enumerate(tqdm(train_loader, desc="Training", leave=False)):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            self.optimizer.zero_grad()
            loss, metrics = self.calculate_loss(batch, train=True)
            loss.backward()
            if self.clip_delta >= 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_delta)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
            if self.logger is not None:
                step = i + self.n_steps_per_epoch * epoch
                self.logger.log({"train_loss_batch": loss.item()}, step=step)
                self.logger.log({f"train_{k}_batch": v for k, v in metrics.items()}, step=step)
            accs.append(metrics["accuracy"])
        print("train Accuracy:", np.mean(accs))

    @torch.no_grad()
    def eval_model(self, data_loader, epoch=None, eval_type=None):
        self.model.eval()
        correct, count = 0.0, 0
        for batch in data_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            _, metrics = self.calculate_loss(batch, train=False)
            correct += metrics["accuracy"] * batch["image"].shape[0]
            count += batch["image"].shape[0]
        eval_acc = correct / count
        if self.logger is not None:
            if epoch is not None:
                self.logger.log({"eval_accuracy": eval_acc}, step=self.n_steps_per_epoch * (epoch + 1))
            else:
                self.logger.log({f"{eval_type}_accuracy": eval_acc},
                                step=self.n_steps_per_epoch * (self.args["n_epochs"] + 1))
        return eval_acc

    # -- checkpoints --------------------------------------------------------------
    @property
    def save_path(self):
        return os.path.join(self.log_dir, f"{self.model_name}_{self.args['dataset']}_{self.seed}")

    def save_model(self, step=0):
        os.makedirs(self.log_dir, exist_ok=True)
        state_dict = {"params": self.model.state_dict(), "batch_stats": None,
                      "model_name": self.model_name, "model_hparams": self.model_hparams, "step": step}
        torch.save(state_dict, f"{self.save_path}_params.pt")
        with open(f"{self.save_path}_args.json", "w") as f:
            json.dump(self.args, f)

    def load_model(self):
        state_dict = torch.load(f"{self.save_path}_params.pt", map_location=self.device)
        self.model.load_state_dict(state_dict["params"])

    def checkpoint_exists(self):
        return os.path.isfile(f"{self.save_path}_params.pt")

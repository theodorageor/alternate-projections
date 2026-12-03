"""PyTorch port of src/training/lenet_trainer.py (projected-bayes).

Loss: mean softmax cross-entropy against one-hot labels (optax
softmax_cross_entropy(...).mean()). Accuracy: argmax of logits vs argmax of labels.
"""
import torch

from src.training.base_trainer import TrainerModule


class LeNet_Trainer(TrainerModule):

    def calculate_loss(self, batch, train: bool):
        imgs, labels = batch["image"], batch["label"]
        logits = self.model(imgs)
        loss = -(labels * torch.log_softmax(logits, dim=-1)).sum(-1).mean()
        acc = (logits.argmax(dim=-1) == labels.argmax(dim=-1)).float().mean()
        return loss, {"accuracy": acc.item()}

from .configs import get_model_hyperparams, get_optimizer_hyperparams
from .lenet_trainer import LeNet_Trainer

TRAINERS = {
    "lenet": LeNet_Trainer,
}

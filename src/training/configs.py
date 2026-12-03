"""PyTorch port of src/training/configs.py (projected-bayes), LeNet / MLP part."""


def get_model_hyperparams(n_classes, model_name):
    if model_name == "LeNet":
        return {"output_dim": n_classes, "activation": "tanh"}
    raise ValueError(f"Configs for Model {model_name} not implemented yet.")


def get_optimizer_hyperparams(model_name):
    if model_name in ["LeNet", "MLP"]:
        return "adamw", {"lr": 1e-3, "weight_decay": 0.001}
    raise ValueError(f"Configs for Model {model_name} not implemented yet.")

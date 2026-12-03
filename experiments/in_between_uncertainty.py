"""PyTorch port of experiments/in_between_uncertainty.py (projected-bayes).

Reproduces the toy regression of Figure 4: compares the in-between
uncertainty of the projected posterior with linearised, sampled, diagonal and
last-layer Laplace.

Run from the repository root, after training:
    python -m src.training.train_fc
    python -m experiments.in_between_uncertainty

Settings kept from the released code (they differ from the paper in places):
  * all 100 training points form ONE batch and n_iterations = 1, so the
    projection is a single exact projection (the alternating loop is not
    exercised in this experiment)
  * alpha = 0.5 (the paper's appendix says 1.0)
  * GGN = J^T J, i.e. without the likelihood precision rho
  * 200 samples; projected posterior with the linearised predictive, the
    Laplace baselines as in the original (sampled/diagonal/last-layer with the
    plain network, linearised Laplace with the linearised one)

Differences from the original:
  * the loss-projected posterior is written in but switched off
    (RUN_LOSS_PROJECTION) until its sampler is ported
  * the projected-posterior panel, commented out in the original plot, is shown
"""
import os

import matplotlib.pyplot as plt
import torch

from src.laplace.last_layer.extract_last_layer import last_layer_ggn, last_layer_slice
from src.models.fc import FC_NN
from src.sampling.precompute_inv import vectorize_model
from src.sampling.predictive_samplers import sample_predictive
from src.sampling.projection_sampling import sample_projections

RUN_LOSS_PROJECTION = False   # switch on once projection_loss_sampling.py is ported


def f(x):
    return torch.cos(4 * x + 0.8)


def sse_loss_per_datapoint(preds, y):
    preds = preds.squeeze()
    y = y.squeeze()
    residual = preds - y
    return residual ** 2


# ---------------------------------------------------------------- load MAP
param_dict = torch.load("./checkpoints/syntetic_regression.pt", weights_only=False)
stats = param_dict["train_stats"]
X_train, Y_train, X_val, Y_val, D = (stats["x_train"], stats["y_train"], stats["x_val"],
                                     stats["y_val"], stats["n_params"])
model = FC_NN(**stats["model_config"])
model.load_state_dict(param_dict["params"])
model.eval()
params_vec, model_vec_apply = vectorize_model(model)
model_fn = model_vec_apply                       # predictive samplers take the flat-vector model

X_train_batched = X_train.reshape(-1, 100, 1)
Y_train_batched = Y_train.reshape(-1, 100, 1)
output_dim = 1
n_samples = 200
torch.manual_seed(0)
n_iterations = 1
x_track = X_train_batched[0]
y_track = Y_train_batched[0]
eps = torch.randn(n_samples, D)
alpha = 0.5


def summarise(predictive):
    return predictive.mean(0).squeeze(), predictive.std(0).squeeze()


# ------------------------------------------------------ projected posterior
proj_samples, metrics = sample_projections(model_vec_apply, params_vec, eps, alpha,
                                           X_train_batched, output_dim, n_iterations,
                                           x_track, D, verbose=True)
print("Projected posterior metrics:", metrics)
proj_predictive = sample_predictive(proj_samples, params_vec, model_fn, X_val, True)
proj_mean, proj_std = summarise(proj_predictive)

# ------------------------------------------------- loss-projected posterior
if RUN_LOSS_PROJECTION:
    from src.sampling.projection_loss_sampling import sample_loss_projections
    loss_proj_samples, metrics = sample_loss_projections(
        model_vec_apply, sse_loss_per_datapoint, params_vec, eps, alpha,
        X_train_batched, Y_train_batched, n_iterations, x_track, y_track, D,
        None, False, False)
    loss_proj_predictive = sample_predictive(loss_proj_samples, params_vec, model_fn, X_val, True)
    loss_proj_mean, loss_proj_std = summarise(loss_proj_predictive)

# --------------------------------------- full linearised / sampled Laplace
J = torch.func.jacfwd(model_vec_apply, argnums=0)(params_vec, X_train)   # (N, 1, D)
J = J.squeeze()
ggn = J.T @ J
L = torch.linalg.cholesky(torch.linalg.inv(ggn + alpha * torch.eye(D)))
full_samples = params_vec + eps @ L.T                                   # each row: theta_MAP + L eps

linearised_mean, linearised_std = summarise(sample_predictive(full_samples, params_vec, model_fn, X_val, True))
sampled_mean, sampled_std = summarise(sample_predictive(full_samples, params_vec, model_fn, X_val, False))

# ------------------------------------------------------- diagonal Laplace
diag_samples = params_vec + eps / torch.sqrt(torch.diag(ggn) + alpha)
diag_mean, diag_std = summarise(sample_predictive(diag_samples, params_vec, model_fn, X_val, False))

# ----------------------------------------------------- last-layer Laplace
ll = last_layer_slice(model)
ggn_ll = last_layer_ggn(model_vec_apply, params_vec, X_train, ll, "regression")
prec = ggn_ll + alpha * torch.eye(ggn_ll.shape[0])
L_ll = torch.linalg.cholesky(torch.linalg.inv(prec))
ll_eps = torch.randn(n_samples, ggn_ll.shape[0])
last_layer_samples = params_vec.repeat(n_samples, 1)
last_layer_samples[:, ll] = params_vec[ll] + ll_eps @ L_ll.T
last_layer_mean, last_layer_std = summarise(sample_predictive(last_layer_samples, params_vec, model_fn, X_val, False))

# ---------------------------------------------------------------- plotting
X_train, Y_train, X_val, Y_val = X_train.squeeze(), Y_train.squeeze(), X_val.squeeze(), Y_val.squeeze()
with torch.no_grad():
    map_pred = model(X_val.reshape(-1, 1)).squeeze()

panels = [("Kernel Projection Posterior", "Projection Posterior", proj_mean, proj_std)]
if RUN_LOSS_PROJECTION:
    panels.append(("Loss Kernel Projection Posterior", "Projection Posterior", loss_proj_mean, loss_proj_std))
panels += [
    ("Last-Layer Posterior", "Projection Posterior", last_layer_mean, last_layer_std),  # label as in original
    ("Linearised Laplace", "Linearised Laplace", linearised_mean, linearised_std),
    ("Sampled Laplace", "Sampled Laplace", sampled_mean, sampled_std),
    ("Diagonal Laplace", "Diagonal Laplace", diag_mean, diag_std),
]

fig, ax = plt.subplots(ncols=len(panels), figsize=(10 * len(panels), 10))
for a, (title, label, mean, std) in zip(ax, panels):
    line = a.plot(X_val, mean, label=label, marker="None")
    a.fill_between(X_val, mean - std, mean + std, alpha=0.1, color=line[0].get_color())
    a.plot(X_train, Y_train, "o", label="Training Data")
    a.plot(X_val, Y_val, label="Ground Truth")
    a.plot(X_val, map_pred, label="MAP")
    a.set_title(title)
    a.legend()

os.makedirs("figures", exist_ok=True)
plt.savefig("figures/in_between_uncertainty.pdf")
plt.savefig("figures/in_between_uncertainty.png", dpi=60)
print("Saved figures/in_between_uncertainty.pdf")

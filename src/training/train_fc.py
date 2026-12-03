"""PyTorch port of src/training/train_fc.py (projected-bayes).

Trains the small MLP for the in-between uncertainty toy regression (Figure 4)
and saves it to ./checkpoints/syntetic_regression.pt (the original file name,
typo included, is kept for consistency).

Run from the repository root:
    python -m src.training.train_fc

Kept from the original on purpose:
  * same data, model, optimiser, epochs, batch size, rho = 1/noise_var, alpha = 1
  * same loss: negative log-posterior, likelihood term scaled by N/B
  * the original draws its shuffle key from the same data_key every epoch, so
    the batch order is identical in every epoch. We do the same: one fixed
    permutation, drawn once.
"""
import argparse
import math
import os

import matplotlib.pyplot as plt
import torch

from src.losses import sse_loss
from src.models.fc import FC_NN


def f(x):
    return torch.cos(4 * x + 0.8)


def build_inbetween_dataset(N=100, noise_var=0.01, generator=None):
    X_1 = torch.empty(N // 2, 1).uniform_(-1, -0.7, generator=generator)
    X_2 = torch.empty(N // 2, 1).uniform_(0.5, 1, generator=generator)
    X = torch.cat([X_1, X_2], dim=0)
    Y = torch.cos(4 * X + 0.8) + torch.randn(N, 1, generator=generator) * math.sqrt(noise_var)
    return X, Y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=100)
    parser.add_argument("--noise_var", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(args)

    N, noise_var, seed = args.N, args.noise_var, args.seed
    torch.manual_seed(seed)                                  # model init
    data_gen = torch.Generator().manual_seed(seed + 1)       # data and shuffling
    rho = 1 / noise_var
    alpha = 1.0

    X_train, Y_train = build_inbetween_dataset(N=N, noise_var=noise_var, generator=data_gen)
    X_val = torch.linspace(-2, 2, 100).reshape(-1, 1)
    Y_val = f(X_val)

    model_config = dict(in_dims=1, out_dims=1, hidden_dim=10, num_layers=2)
    model = FC_NN(**model_config)
    batch_size = 10
    n_batches = N // batch_size
    D = sum(p.numel() for p in model.parameters())

    log_alpha = math.log(alpha)
    log_rho = math.log(rho)

    def map_loss(x, y):
        B = x.shape[0]
        O = y.shape[-1]
        out = model(x)
        vparams = torch.cat([p.reshape(-1) for p in model.parameters()])
        sse_per_point = torch.stack([sse_loss(o, t) for o, t in zip(out, y)])  # jax.vmap(sse_loss)
        log_likelihood = (
            -N * O / 2 * math.log(2 * math.pi)
            + N * O / 2 * log_rho
            - (N / B) * 0.5 * rho * torch.sum(sse_per_point)
        )
        log_prior = -D / 2 * math.log(2 * math.pi) + D / 2 * log_alpha - 0.5 * alpha * vparams @ vparams
        loss = log_likelihood + log_prior
        return -loss, (log_likelihood, log_prior)

    lr = 1e-3
    n_epochs = 2000
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    perm = torch.randperm(N, generator=data_gen)             # fixed order, as in the original

    print("Starting training...")
    for epoch in range(n_epochs):
        losses, lls, priors = [], [], []
        for i in range(n_batches):
            idx = perm[i * batch_size:(i + 1) * batch_size]
            optim.zero_grad()
            loss, (ll, lp) = map_loss(X_train[idx], Y_train[idx])
            loss.backward()
            optim.step()
            losses.append(loss.item()); lls.append(ll.item()); priors.append(lp.item())
        if epoch % 100 == 0 or epoch == n_epochs - 1:
            print(f"epoch={epoch}, log likelihood loss={sum(lls)/len(lls):.2f}, "
                  f"loss={sum(losses)/len(losses):.2f}, prior loss={sum(priors)/len(priors):.2f}")

    # Plot the results
    os.makedirs("figures", exist_ok=True)
    model.eval()
    with torch.no_grad():
        plt.plot(X_train, Y_train, "o")
        plt.plot(X_val, Y_val, label="True function")
        plt.plot(X_val, model(X_val), label="Predictions")
    plt.legend()
    plt.savefig("figures/trained_inbetween_data.pdf")

    # Save learned parameters
    os.makedirs("checkpoints", exist_ok=True)
    train_stats_dict = {
        "x_train": X_train, "y_train": Y_train,
        "x_val": X_val, "y_val": Y_val,
        "model_config": model_config, "n_params": D,
    }
    torch.save({"args": vars(args), "params": model.state_dict(), "alpha": alpha,
                "rho": rho, "train_stats": train_stats_dict},
               "checkpoints/syntetic_regression.pt")
    print("Saved checkpoints/syntetic_regression.pt")

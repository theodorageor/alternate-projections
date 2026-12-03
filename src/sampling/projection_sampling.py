"""PyTorch port of src/sampling/projection_sampling.py (projected-bayes).

Draws samples from the projected posterior
    theta = theta_MAP + alpha^{-1/2} * P eps,   eps ~ N(0, I),
where P is the projection onto the GGN kernel, computed with alternating
projections (precompute_inv.py + alternating_projections.py).

Also estimates the kernel dimension with Hutchinson's estimator,
    dim(kernel) = Tr(P) ~= mean_i eps_i^T (P eps_i),
and, optionally, the closed-form prior precision of Lemma 3.4,
    alpha* = ||theta_MAP||^2 / (P_total - dim(kernel)).

Conventions (same as the other ported files):
    model_fn(params_vec, x) -> outputs of shape (batch_size, output_dims)
    params_vec is a flat 1-D tensor of length n_params.
    eps has shape (n_samples, n_params) and is standard normal.
Samples are returned as a flat tensor (n_samples, n_params); each row can be
passed straight to model_fn. (The JAX code unflattened them into pytrees;
pass `unflatten_fn` if you want that.)

The OOD variant of the original file (sample_projections_ood_dataloader) is
experimental, not described in the paper, and is not ported.
"""
from typing import Callable, Optional

import torch
from torch import Tensor
from tqdm import tqdm

from src.sampling.precompute_inv import precompute_inv
from src.sampling.alternating_projections import kernel_proj_vp


def _finish(params_vec: Tensor, eps: Tensor, projected: Tensor, alpha: float,
            n_params: int, use_optimal_alpha: bool,
            unflatten_fn: Optional[Callable]):
    """Hutchinson trace, optional alpha*, and the final samples (shared by both samplers)."""
    trace_proj = (eps * projected).sum(dim=1).mean()          # mean_i eps_i . P eps_i
    if use_optimal_alpha:
        print("Initial alpha:", alpha)
        alpha = (params_vec @ params_vec) / (n_params - trace_proj)
        print("Optimal alpha:", float(alpha))
    alpha = torch.as_tensor(alpha, dtype=params_vec.dtype, device=params_vec.device)
    posterior_samples = params_vec + projected / torch.sqrt(alpha)   # (n_samples, n_params)
    if unflatten_fn is not None:
        posterior_samples = [unflatten_fn(s) for s in posterior_samples]
    metrics = {"kernel_dim": float(trace_proj), "alpha": float(alpha)}
    return posterior_samples, metrics


def _project_in_groups(eps_like: Tensor, vmap_dim: int, **kw) -> Tensor:
    """Project the rows of eps_like, `vmap_dim` rows at a time (like the original
    jax.lax.map over jax.vmap groups). Use vmap_dim=1 for one sample at a time."""
    vmap_dim = max(1, min(vmap_dim, eps_like.shape[0]))
    return torch.cat([kernel_proj_vp(group, **kw)
                      for group in torch.split(eps_like, vmap_dim)])


@torch.no_grad()
def sample_projections(
    model_fn: Callable,
    params_vec: Tensor,
    eps: Tensor,
    alpha: float,
    x_train_batched: Tensor,
    output_dims: int,
    n_iterations: int,
    x_val: Tensor,
    n_params: int,
    unflatten_fn: Optional[Callable] = None,
    use_optimal_alpha: bool = False,
    threshold: float = 1e-3,
    acceleration: bool = False,
    verbose: bool = False,
    vmap_dim: int = 5,
):
    """Projected-posterior samples when all training data fits in memory.

    x_train_batched: (n_batches, batch_size, *input_shape)
    eps:             (n_samples, n_params), standard normal
    Returns (posterior_samples, {"kernel_dim", "alpha"}).
    """
    batched_eigvecs, batched_inv_eigvals = precompute_inv(
        model_fn, params_vec, x_train_batched, output_dims, threshold=threshold)

    projected = _project_in_groups(                            # replaces jax.vmap
        eps, vmap_dim, model_fn=model_fn, params=params_vec,
        x_train_batched=x_train_batched, batched_eigvecs=batched_eigvecs,
        batched_inv_eigvals=batched_inv_eigvals, output_dims=output_dims,
        n_iterations=n_iterations, x_val=x_val, acceleration=acceleration,
        verbose=verbose)
    return _finish(params_vec, eps, projected, alpha, n_params,
                   use_optimal_alpha, unflatten_fn)


def _get_inputs(batch):
    """Inputs from a DataLoader batch: dict with 'image' (original code) or (x, y) tuple."""
    if isinstance(batch, dict):
        return batch["image"]
    if isinstance(batch, (list, tuple)):
        return batch[0]
    return batch


@torch.no_grad()
def sample_projections_dataloader(
    model_fn: Callable,
    params_vec: Tensor,
    eps: Tensor,
    alpha: float,
    train_loader,
    sample_batch_size: int,
    seed: int,
    output_dims: int,
    n_iterations: int,
    x_val: Tensor,
    n_params: int,
    unflatten_fn: Optional[Callable] = None,
    use_optimal_alpha: bool = False,
    threshold: float = 1e-3,
    acceleration: bool = False,
    verbose: bool = False,
    vmap_dim: int = 5,
):
    """Projected-posterior samples for data that comes from a DataLoader.

    Same scheme as the original code: each DataLoader chunk is split into
    small batches of size `sample_batch_size`, and `n_iterations` full sweeps
    of alternating projections are run over THAT chunk before moving on to
    the next one. The dataset is traversed once. (Lemma 4.1 instead repeats
    sweeps over the whole dataset; this is the cheaper approximation the
    authors use.)
    """
    torch.manual_seed(seed)
    device = params_vec.device
    projected = eps.clone()
    for batch in tqdm(train_loader, desc="Projecting", leave=False):
        x_data = _get_inputs(batch).to(device=device, dtype=params_vec.dtype)
        n_batches = x_data.shape[0] // sample_batch_size
        if n_batches == 0:
            continue                                            # chunk smaller than one batch
        x_train_batched = x_data[:n_batches * sample_batch_size].reshape(
            (n_batches, sample_batch_size) + x_data.shape[1:])

        batched_eigvecs, batched_inv_eigvals = precompute_inv(
            model_fn, params_vec, x_train_batched, output_dims, threshold=threshold)

        projected = _project_in_groups(
            projected, vmap_dim, model_fn=model_fn, params=params_vec,
            x_train_batched=x_train_batched, batched_eigvecs=batched_eigvecs,
            batched_inv_eigvals=batched_inv_eigvals, output_dims=output_dims,
            n_iterations=n_iterations, x_val=x_val, acceleration=acceleration,
            verbose=verbose)
        del x_train_batched, x_data, batched_eigvecs, batched_inv_eigvals

    return _finish(params_vec, eps, projected, alpha, n_params,
                   use_optimal_alpha, unflatten_fn)

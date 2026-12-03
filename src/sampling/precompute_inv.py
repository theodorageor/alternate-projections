"""PyTorch port of src/sampling/precompute_inv.py (projected-bayes).

For every small batch of training data, compute the eigendecomposition of the
batch Gram matrix J_b J_b^T (size S*O x S*O), where J_b is the Jacobian of the
network outputs on that batch with respect to the flat parameter vector.
The pseudo-inverse is stored as (eigvecs, inv_eigvals), so that

    (J_b J_b^T)^+ u = eigvecs @ (inv_eigvals * (eigvecs.T @ u)),

which is what the alternating-projection step uses.

Conventions (same as the JAX code):
    model_fn(params_vec, x) -> outputs of shape (batch_size, output_dims)
    params_vec is a single flat 1-D tensor holding all network parameters.
"""
from typing import Callable, Literal, Tuple

import torch
from torch import Tensor
from torch.func import functional_call, jacrev, jvp, vjp, vmap


# --------------------------------------------------------------------------- #
# Helper: turn an nn.Module into model_fn(params_vec, x) (JAX's vectorize_nn) #
# --------------------------------------------------------------------------- #
def vectorize_model(model: torch.nn.Module) -> Tuple[Tensor, Callable]:
    """Return (params_vec, model_fn) where model_fn(params_vec, x) runs `model`.

    Buffers (e.g. BatchNorm running stats) are kept fixed. Put the model in
    eval() mode before calling this so BatchNorm uses its running statistics.
    """
    names = [n for n, _ in model.named_parameters()]
    shapes = [p.shape for _, p in model.named_parameters()]
    numels = [p.numel() for _, p in model.named_parameters()]
    buffers = {n: b.detach() for n, b in model.named_buffers()}
    params_vec = torch.cat([p.detach().reshape(-1) for _, p in model.named_parameters()])

    def unflatten(vec: Tensor) -> dict:
        chunks = torch.split(vec, numels)
        return {n: c.view(s) for n, c, s in zip(names, chunks, shapes)}

    def model_fn(vec: Tensor, x: Tensor) -> Tensor:
        return functional_call(model, (unflatten(vec), buffers), (x,))

    return params_vec, model_fn


# --------------------------------------------------------------------------- #
# Core pieces                                                                 #
# --------------------------------------------------------------------------- #
def kernel_vp(fn: Callable, v: Tensor, params: Tensor) -> Tensor:
    """Compute J J^T v without forming J (VJP, then JVP).

    fn: params -> outputs of shape (batch_size, output_dims)
    v:  tensor with the same shape as fn's output
    """
    _, vjp_fn = vjp(fn, params)
    (Jtv,) = vjp_fn(v)                 # J^T v, shape (P,)
    _, JJtv = jvp(fn, (params,), (Jtv,))  # J (J^T v), shape like outputs
    return JJtv


def _pseudo_inverse_eig(JJt: Tensor, threshold: float) -> Tuple[Tensor, Tensor]:
    """Eigendecompose a symmetric PSD matrix and invert eigenvalues > threshold."""
    eigvals, eigvecs = torch.linalg.eigh(JJt)
    keep = eigvals >= threshold
    inv_eigvals = torch.where(keep, 1.0 / torch.where(keep, eigvals, torch.ones_like(eigvals)),
                              torch.zeros_like(eigvals))
    return eigvecs, inv_eigvals


def compute_JJt_matrix_free(model_fn: Callable, params: Tensor, x: Tensor,
                            output_dims: int) -> Tensor:
    """Build J J^T (S*O x S*O) column by column with kernel_vp (low memory).

    Equivalent to the JAX code's jax.jacfwd(kvp)(...): apply J J^T to every
    standard basis vector of the output space.
    """
    batch_size = x.shape[0]
    n = batch_size * output_dims
    fn = lambda p: model_fn(p, x)
    basis = torch.eye(n, dtype=params.dtype, device=params.device)
    basis = basis.reshape(n, batch_size, output_dims)
    cols = vmap(lambda e: kernel_vp(fn, e, params))(basis)  # (n, S, O)
    JJt = cols.reshape(n, n).T  # column k = J J^T e_k
    return 0.5 * (JJt + JJt.T)  # symmetrise away round-off


def compute_JJt_explicit(model_fn: Callable, params: Tensor, x: Tensor,
                         output_dims: int) -> Tensor:
    """Build J explicitly (S*O x P) and return J J^T. Simple but uses more memory."""
    batch_size = x.shape[0]
    J = jacrev(lambda p: model_fn(p, x))(params)  # (S, O, P)
    J = J.reshape(batch_size * output_dims, -1)
    return J @ J.T


# --------------------------------------------------------------------------- #
# Public API (mirrors the JAX file)                                           #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def precompute_inv_batch(model_fn: Callable, params: Tensor, x_batch: Tensor,
                         output_dims: int, threshold: float = 1e-7,
                         method: Literal["explicit", "matrix_free"] = "explicit"
                         ) -> Tuple[Tensor, Tensor]:
    """Eigvecs and pseudo-inverted eigvals of J J^T for one batch."""
    if method == "explicit":
        JJt = compute_JJt_explicit(model_fn, params, x_batch, output_dims)
    else:
        JJt = compute_JJt_matrix_free(model_fn, params, x_batch, output_dims)
    return _pseudo_inverse_eig(JJt, threshold)


@torch.no_grad()
def precompute_inv(model_fn: Callable, params: Tensor, x_train_batched: Tensor,
                   output_dims: int, threshold: float = 1e-3,
                   method: Literal["explicit", "matrix_free"] = "matrix_free"
                   ) -> Tuple[Tensor, Tensor]:
    """Precompute the pseudo-inverses for all batches.

    x_train_batched: shape (n_batches, batch_size, *input_shape)
    Returns:
        eigvecs:     (n_batches, S*O, S*O)
        inv_eigvals: (n_batches, S*O)
    """
    all_vecs, all_inv = [], []
    for x in x_train_batched:  # replaces jax.lax.scan
        vecs, inv = precompute_inv_batch(model_fn, params, x, output_dims,
                                         threshold=threshold, method=method)
        all_vecs.append(vecs)
        all_inv.append(inv)
    return torch.stack(all_vecs), torch.stack(all_inv)


def apply_JJt_pinv(eigvecs: Tensor, inv_eigvals: Tensor, u: Tensor) -> Tensor:
    """(J J^T)^+ u using the stored decomposition. u has shape (S*O,)."""
    return eigvecs @ (inv_eigvals * (eigvecs.T @ u))

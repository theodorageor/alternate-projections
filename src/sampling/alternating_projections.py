"""PyTorch port of src/sampling/alternating_projections.py (projected-bayes).

Projects a vector onto the kernel of the GGN with von Neumann's alternating
projections (Lemma 4.1 of the paper):

    I - P(M^T M) = lim_{t->inf} ( prod_b (I - P(M_b^T M_b)) )^t

Each per-batch projection is
    v  <-  v - J_b^T (J_b J_b^T)^+ J_b v
where (J_b J_b^T)^+ comes from precompute_inv.py as (eigvecs, inv_eigvals),
J_b v is a JVP and J_b^T u is a VJP, so J_b is never stored.

Conventions (same as the JAX code and precompute_inv.py):
    model_fn(params_vec, x) -> outputs of shape (batch_size, output_dims)
    params_vec and vec are flat 1-D tensors of length P.
"""
from typing import Callable

import torch
from torch import Tensor
from torch.func import jvp, vjp, vmap


def _orth_proj_vp(v: Tensor, model_fn: Callable, params: Tensor, x: Tensor,
                  eigvecs: Tensor, inv_eigvals: Tensor, output_dims: int) -> Tensor:
    """One projection onto the kernel of a single batch: v - J^T (J J^T)^+ J v."""
    fn = lambda p: model_fn(p, x)
    _, Jv = jvp(fn, (params,), (v,))                        # J v, shape (S, O)
    JJt_inv_Jv = eigvecs.T @ Jv.reshape(-1)                  # Q^T (J v)
    JJt_inv_Jv = eigvecs @ (inv_eigvals * JJt_inv_Jv)        # Q Lambda^+ Q^T (J v)
    JJt_inv_Jv = JJt_inv_Jv.reshape(x.shape[0], output_dims)
    _, vjp_fn = vjp(fn, params)
    (Jt_JJt_inv_Jv,) = vjp_fn(JJt_inv_Jv)                   # J^T (...), shape (P,)
    return v - Jt_JJt_inv_Jv


@torch.no_grad()
def kernel_proj_vp(
        vec: Tensor,
        model_fn: Callable,
        params: Tensor,
        x_train_batched: Tensor,
        batched_eigvecs: Tensor,
        batched_inv_eigvals: Tensor,
        output_dims: int,
        n_iterations: int,
        x_val: Tensor,
        acceleration: bool = False,
        verbose: bool = True,
) -> Tensor:
    """Alternating projections of `vec` onto the intersection of all batch kernels.

    x_train_batched:     (n_batches, batch_size, *input_shape)
    batched_eigvecs:     (n_batches, S*O, S*O)   from precompute_inv
    batched_inv_eigvals: (n_batches, S*O)        from precompute_inv
    n_iterations:        number of full sweeps over all batches (t_max)
    x_val:               a batch of inputs, used only for the printed check
    acceleration:        extrapolation step after each sweep (as in the original
                         code; not described in the paper). Default off.

    `vec` can be one vector (P,) or a stack of vectors (n, P). A stack is
    projected all at once with torch.func.vmap (the original code does the
    same with jax.vmap); each row gets exactly the same computation as a
    single vector would. With a stack, the printed check is the mean over rows.
    """
    batched = vec.dim() == 2
    proj = (vmap(_orth_proj_vp, in_dims=(0, None, None, None, None, None, None))
            if batched else _orth_proj_vp)

    v = vec
    for it in range(n_iterations):                      # replaces jax.lax.fori_loop
        Qv = v
        for x, eigvecs, inv_eigvals in zip(x_train_batched, batched_eigvecs,
                                           batched_inv_eigvals):  # replaces jax.lax.scan
            Qv = proj(Qv, model_fn, params, x, eigvecs, inv_eigvals, output_dims)

        if acceleration:
            # line search along the direction the sweep moved in (row by row)
            d = v - Qv
            t_k = (v * d).sum(-1, keepdim=True) / (d * d).sum(-1, keepdim=True)
            out = t_k * Qv + (1 - t_k) * v
        else:
            out = Qv

        if verbose:
            # same quantities as the original jax.debug.print
            rows = out if batched else out.unsqueeze(0)
            proj_norm = (rows * rows).sum(-1)
            fn_val = lambda p: model_fn(p, x_val)
            kernel_norm = torch.stack([torch.linalg.norm(jvp(fn_val, (params,), (r,))[1])
                                       for r in rows])
            print(f"Iteration: {it} Proj Norm: {proj_norm.mean().item():.6g} "
                  f"Kernel Check: {(kernel_norm / proj_norm).mean().item():.6g}")
        v = out
    return v


@torch.no_grad()
def kernel_proj_vp_batch(
        vec: Tensor,
        model_fn: Callable,
        params: Tensor,
        x_batch: Tensor,
        eigvecs: Tensor,
        inv_eigvals: Tensor,
        output_dims: int,
) -> Tensor:
    """A single projection onto the kernel of one batch (no sweeps)."""
    return _orth_proj_vp(vec, model_fn, params, x_batch, eigvecs, inv_eigvals, output_dims)

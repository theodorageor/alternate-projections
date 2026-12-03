"""PyTorch port of src/sampling/predictive_samplers.py (projected-bayes).

Turns posterior weight samples into predictive samples, i.e. network outputs
on test inputs, one per weight sample. Three predictors:

  linearized (default, used in the paper):
      f_lin(theta, x) = f(theta_MAP, x) + J(x) (theta - theta_MAP)      (one JVP)
  sampled (plain network):
      f(theta, x)
  second order ("hessian"):
      f(theta_MAP, x) + J(x) d + 1/2 d^T H(x) d,   d = theta - theta_MAP

Conventions (same as the other ported files):
    model_fn(params_vec, x) -> outputs of shape (batch_size, output_dims)
    posterior_samples: tensor (n_samples, n_params) as returned by
    projection_sampling.py, or any iterable of flat parameter vectors.
Returns a tensor of shape (n_samples, batch_size, output_dims).
"""
from typing import Callable, Iterable, Union

import torch
from torch import Tensor
from torch.func import jvp

Samples = Union[Tensor, Iterable[Tensor]]


@torch.no_grad()
def sample_predictive(
    posterior_samples: Samples,
    params: Tensor,
    model_fn: Callable,
    x_test: Tensor,
    linearised_laplace: bool = True,
) -> Tensor:
    """Linearized predictive if linearised_laplace=True, else the plain network.

    (The JAX argument posterior_sample_type="Pytree"/"List" only chose between
    vmap and a Python loop; here samples are always looped over.)
    """
    if linearised_laplace:
        return sample_linearised_predictive(posterior_samples, params, model_fn, x_test)
    return sample_laplace(posterior_samples, model_fn, x_test)


def linearized_predictive_posterior(x_test: Tensor, params_sample: Tensor,
                                    param_map: Tensor, pred_map: Tensor,
                                    model_fn: Callable) -> Tensor:
    """f(theta_MAP, x) + J(x) (theta - theta_MAP) for one weight sample."""
    f_test = lambda p: model_fn(p, x_test)
    centered_sample = params_sample - param_map
    _, centered_pred = jvp(f_test, (param_map,), (centered_sample,))
    return centered_pred + pred_map


@torch.no_grad()
def sample_linearised_predictive(posterior_samples: Samples, params_map: Tensor,
                                 model_fn: Callable, x_test: Tensor) -> Tensor:
    pred_map = model_fn(params_map, x_test)          # computed once, reused
    return torch.stack([
        linearized_predictive_posterior(x_test, s, params_map, pred_map, model_fn)
        for s in posterior_samples
    ])


@torch.no_grad()
def sample_laplace(posterior_samples: Samples, model_fn: Callable,
                   x_test: Tensor) -> Tensor:
    """Plain (nonlinear) network evaluated at each weight sample."""
    return torch.stack([model_fn(s, x_test) for s in posterior_samples])


@torch.no_grad()
def sample_hessian_predictive(posterior_samples: Samples, model_fn: Callable,
                              params: Tensor, x_val: Tensor) -> Tensor:
    """Second-order Taylor predictive around theta_MAP.

    d^T H d is computed for every output at once as the second directional
    derivative of f along d (a JVP of a JVP), so the Hessian is never formed.
    The JAX version builds a Jacobian with jacrev and assumes one output per
    input; this version gives the same result and works for any output_dims.
    """
    f_test = lambda p: model_fn(p, x_val)
    out = []
    for s in posterior_samples:
        delta = s - params
        dir_deriv = lambda p: jvp(f_test, (p,), (delta,))[1]          # J(p) d
        (pred_map, lin_pred), (_, dHd) = (
            jvp(f_test, (params,), (delta,)),
            jvp(dir_deriv, (params,), (delta,)),                       # d^T H d
        )
        out.append(pred_map + lin_pred + 0.5 * dHd)
    return torch.stack(out)

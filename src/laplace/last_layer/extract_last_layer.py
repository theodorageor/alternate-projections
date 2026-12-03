"""PyTorch port of src/laplace/last_layer/extract_last_layer.py (projected-bayes).

GGN restricted to the "last-layer" parameters: all other parameters are held
fixed and the Jacobian is taken only with respect to the chosen slice of the
flat parameter vector.

Which parameters count as "last layer" (consistency note): in the JAX code,
N_llla = size of the last leaf of the parameter pytree. Flax sorts leaves
alphabetically, so the last leaf is the final layer's *kernel* (weights) and
the final *bias* is NOT included. Use `last_layer_slice` to get exactly that
slice for a PyTorch model.
"""
from typing import Callable, Literal

import torch
from torch import Tensor
from torch.func import jacrev


def last_layer_slice(model: torch.nn.Module) -> slice:
    """Slice of the flat parameter vector holding the last Linear layer's weight
    (bias excluded), matching the JAX code's choice."""
    offset, last = 0, None
    for name, p in model.named_parameters():
        if name.endswith("weight") and p.dim() == 2:
            last = (offset, offset + p.numel())
        offset += p.numel()
    return slice(*last)


def last_layer_ggn(model_fn: Callable, params_vec: Tensor, x_batch: Tensor,
                   ll_slice: slice,
                   likelihood: Literal["classification", "regression"] = "classification"
                   ) -> Tensor:
    """GGN over the parameters in `ll_slice`; the rest are kept at their values."""
    params_ll = params_vec[ll_slice]

    def last_layer_model_fn(p_ll):
        full = torch.cat([params_vec[:ll_slice.start].detach(), p_ll,
                          params_vec[ll_slice.stop:].detach()])   # stop_gradient on the rest
        return model_fn(full, x_batch)

    J_ll = jacrev(last_layer_model_fn)(params_ll)            # (B, O, N_ll)
    n_ll = params_ll.numel()
    if likelihood == "regression":
        J_ll = J_ll.reshape(-1, n_ll)
        return J_ll.T @ J_ll
    elif likelihood == "classification":
        pred = torch.softmax(model_fn(params_vec, x_batch), dim=1).detach()  # (B, O)
        H = torch.diag_embed(pred) - torch.einsum("bo,bi->boi", pred, pred)  # (B, O, O)
        return torch.einsum("bom,boi,bin->mn", J_ll, H, J_ll)
    raise ValueError("Invalid likelihood")

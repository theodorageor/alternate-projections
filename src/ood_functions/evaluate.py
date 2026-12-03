"""PyTorch port of src/ood_functions/evaluate.py (projected-bayes), classification part.

evaluate(): for every test batch, predictive samples (one per posterior sample),
  y_prob   = mean over samples of softmax(predictive)      -> the Bayesian prediction
  y_var    = variance over samples of softmax(predictive)  -> uncertainty per class
  nll      = -(mean over samples of log_softmax) . y_true  (as in the original:
             E[log p], not log E[p])
evaluate_map(): the same with the MAP network only (no variance).
"""
import torch

from src.sampling.predictive_samplers import sample_predictive


def _labels_one_hot(y, num_classes):
    return torch.nn.functional.one_hot(y, num_classes).float() if y.dim() == 1 else y


@torch.no_grad()
def evaluate(test_loader, posterior_samples, params, model_fn, eval_args):
    device = params.device
    all_y_prob, all_y_log_prob, all_y_true, all_y_var, all_y_sample_probs = [], [], [], [], []
    for batch in test_loader:
        x_test = batch["image"].to(device)
        y_test = _labels_one_hot(batch["label"].to(device), 10)
        predictive_samples = sample_predictive(posterior_samples, params, model_fn, x_test,
                                               linearised_laplace=eval_args["linearised_laplace"])
        probs = torch.softmax(predictive_samples, dim=-1)              # (S, B, C)
        all_y_prob.append(probs.mean(0))
        all_y_log_prob.append(torch.log_softmax(predictive_samples, dim=-1).mean(0))
        all_y_var.append(probs.std(0, unbiased=False) ** 2)            # jnp.std is the biased std
        all_y_sample_probs.append(probs)
        all_y_true.append(y_test)

    all_y_prob = torch.cat(all_y_prob)
    all_y_log_prob = torch.cat(all_y_log_prob)
    all_y_true = torch.cat(all_y_true)[..., :all_y_log_prob.shape[-1]]
    all_y_var = torch.cat(all_y_var)
    all_y_sample_probs = torch.cat(all_y_sample_probs, dim=1)

    metrics = {
        "conf": all_y_prob.max(dim=1).values.mean().item(),
        "nll": (-(all_y_log_prob * all_y_true).sum(-1)).mean().item(),
        "acc": (all_y_prob.argmax(1) == all_y_true.argmax(1)).float().mean().item(),
    }
    return (metrics, all_y_prob.cpu().numpy(), all_y_true.cpu().numpy(),
            all_y_var.cpu().numpy(), all_y_sample_probs.cpu().numpy())


@torch.no_grad()
def evaluate_map(test_loader, params, model_fn, eval_args):
    device = params.device
    all_y_prob, all_y_log_prob, all_y_true = [], [], []
    for batch in test_loader:
        x_test = batch["image"].to(device)
        y_test = _labels_one_hot(batch["label"].to(device), 10)
        logits = model_fn(params, x_test)
        all_y_prob.append(torch.softmax(logits, -1))
        all_y_log_prob.append(torch.log_softmax(logits, -1))
        all_y_true.append(y_test)
    all_y_prob = torch.cat(all_y_prob)
    all_y_log_prob = torch.cat(all_y_log_prob)
    all_y_true = torch.cat(all_y_true)[..., :all_y_log_prob.shape[-1]]
    metrics = {
        "conf": all_y_prob.max(dim=1).values.mean().item(),
        "nll": (-(all_y_log_prob * all_y_true).sum(-1)).mean().item(),
        "acc": (all_y_prob.argmax(1) == all_y_true.argmax(1)).float().mean().item(),
    }
    return metrics, all_y_prob.cpu().numpy(), all_y_true.cpu().numpy(), None, None

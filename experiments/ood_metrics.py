"""PyTorch port of experiments/ood_metrics.py (projected-bayes), MNIST family.

Example (as in the original's comments):
    python -m experiments.ood_metrics --dataset MNIST --model LeNet --posterior_type Projection \
        --experiment MNIST-OOD --parameter_path ./checkpoints/MNIST/LeNet_MNIST_0_params \
        --posterior_path ./checkpoints/posterior_samples/MNIST/LeNet/mnist_samples_sample_seed_0_params \
        --ood_batch_size 128 --num_samples_per_class 500

Experiments: MNIST-OOD / FMNIST-OOD (in-distribution test set vs MNIST, FMNIST,
KMNIST, EMNIST; Table 3) and R-MNIST / R-FMNIST (rotated test sets; Fig. 6).
The in-distribution metrics of Table 2 (acc, conf, nll, ece, mce, brier) come
from the R-MNIST/R-FMNIST run at angle 0.

Kept from the original:
  * datasets drawn with seed 10, 500 images per class
  * linearised predictive for Projection, plain network for MAP
  * --prior_precision rescales the samples as (sample - MAP) * value + MAP
    (note: this MULTIPLIES the spread by the value)
  * the same three AUROCs, which the original stores under these keys:
      "auroc"       from compute_metrics: max mean probability. For
                    posterior_type "Projection" the original then OVERWRITES it
                    with the score 1 - max over (samples, classes) of the
                    sample probabilities. Reproduced as is.
      "score_auroc" predictive variance: max over classes of Var[softmax]
  * results saved to ./results/<dataset>/<model>/<experiment>/<posterior_type>[_prec_<p>]_<run_name>_metrics.pt
Added: a printed summary; --data_path, --device.
Fixed: Brier/ECE/MCE use the labels collected together with the predictions
(the original re-reads them from a shuffled loader; see metrics.py).
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.data.all_datasets import get_ood_datasets
from src.data.utils import get_output_dim
from src.models import MODELS_DICT
from src.ood_functions.evaluate import evaluate, evaluate_map
from src.ood_functions.metrics import compute_metrics
from src.sampling.precompute_inv import vectorize_model
from src.training import get_model_hyperparams

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, choices=["MNIST", "FMNIST"], default="MNIST")
parser.add_argument("--model", type=str, choices=["LeNet"], default="LeNet")
parser.add_argument("--posterior_type", type=str, choices=["MAP", "Projection", "Loss-Kernel"], default="Projection")
parser.add_argument("--experiment", type=str, choices=["MNIST-OOD", "R-MNIST", "FMNIST-OOD", "R-FMNIST"],
                    default="MNIST-OOD")
parser.add_argument("--parameter_path", type=str, default="./checkpoints/MNIST/LeNet_MNIST_0_params")
parser.add_argument("--posterior_path", type=str,
                    default="./checkpoints/posterior_samples/MNIST/LeNet/mnist_samples_sample_seed_0_params")
parser.add_argument("--ood_batch_size", type=int, default=128)
parser.add_argument("--num_samples_per_class", type=int, default=500)
parser.add_argument("--val", action="store_true", default=False)
parser.add_argument("--linearised_laplace", type=str, default=None,
                    help="if given (any value), use the plain network instead (as in the original)")
parser.add_argument("--prior_precision", type=float, default=None)
parser.add_argument("--run_name", type=str, default="1")
parser.add_argument("--data_path", type=str, default="./data")
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()


def auroc(scores_id, scores_ood):
    """AUROC where a HIGHER score means 'more likely OOD'."""
    labels = np.zeros(len(scores_id) + len(scores_ood), dtype="int32")
    labels[len(scores_id):] = 1
    return roc_auc_score(labels, np.concatenate([scores_id, scores_ood]))


device = args.device
posterior_type = args.posterior_type
experiment = args.experiment

# ---- model and samples ----------------------------------------------------------
output_dim = get_output_dim(args.dataset)
model = MODELS_DICT[args.model](**get_model_hyperparams(output_dim, args.model)).to(device)
model.load_state_dict(torch.load(f"{args.parameter_path}.pt", map_location=device)["params"])
model.eval()
params_vec, model_fn = vectorize_model(model)

posterior_samples = None
prior_precision = args.prior_precision
if posterior_type != "MAP":
    posterior_samples = torch.load(f"{args.posterior_path}.pt", map_location=device)["posterior_samples"]
    if prior_precision is not None:
        posterior_samples = (posterior_samples - params_vec) * prior_precision + params_vec

# ---- data ---------------------------------------------------------------------------
n_samples = output_dim * args.num_samples_per_class
ood_datasets_dict = get_ood_datasets(experiment, ood_batch_size=args.ood_batch_size, n_samples=n_samples,
                                     val=args.val, seed=10, data_path=args.data_path)
ids = list(ood_datasets_dict.keys())
if experiment.endswith("OOD"):                     # put the in-distribution dataset first
    idx = ids.index(args.dataset)
    ids[0], ids[idx] = ids[idx], ids[0]

eval_args = {"likelihood": "classification"}
if args.linearised_laplace is None:
    eval_args["linearised_laplace"] = posterior_type in ["Projection", "Loss-Kernel"]
else:
    eval_args["linearised_laplace"] = False

# ---- evaluate every dataset ---------------------------------------------------------
results_dict = defaultdict(dict)
for i, id in enumerate(ids):
    data_loader = ood_datasets_dict[id]
    if posterior_type == "MAP":
        some_metrics, all_y_prob, all_y_true, all_y_var, all_y_sample_probs = evaluate_map(
            data_loader, params_vec, model_fn, eval_args)
    else:
        some_metrics, all_y_prob, all_y_true, all_y_var, all_y_sample_probs = evaluate(
            data_loader, posterior_samples, params_vec, model_fn, eval_args)
    if i == 0:
        all_y_prob_in = all_y_prob
        if posterior_type != "MAP":
            id_score_ = 1 - all_y_sample_probs.max(axis=(0, -1))
            id_score = all_y_var.max(axis=-1)
    more_metrics = compute_metrics(i, id, all_y_prob, data_loader, all_y_prob_in, all_y_var, benchmark=experiment,
                                   all_y_true=all_y_true)   # fix: labels from the same pass (see metrics.py)
    if i != 0 and posterior_type != "MAP":
        ood_score_ = 1 - all_y_sample_probs.max(axis=(0, -1))
        ood_score = all_y_var.max(axis=-1)
        more_metrics["score_auroc"] = auroc(id_score, ood_score)
        if posterior_type == "Projection":
            more_metrics["auroc"] = auroc(id_score_, ood_score_)
    results_dict[id] = {**some_metrics, **more_metrics}
results_dict = {posterior_type: dict(results_dict)}

# ---- summary and saving ------------------------------------------------------------
print(f"\n{posterior_type} on {experiment} (in-distribution: {ids[0]})")
for id, m in results_dict[posterior_type].items():
    print(f"  {str(id):>8}: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items() if v is not None))

out_dir = f"./results/{args.dataset}/{args.model}/{experiment}"
os.makedirs(out_dir, exist_ok=True)
prec = f"_prec_{prior_precision}" if prior_precision is not None else ""
save_path = f"{out_dir}/{posterior_type}{prec}_{args.run_name}"
torch.save(results_dict, f"{save_path}_metrics.pt")
print(f"Saved {save_path}_metrics.pt")

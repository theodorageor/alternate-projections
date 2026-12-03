"""PyTorch port of experiments/sample_classification.py (projected-bayes).

Example (as in the original bash/sampler_lenet_mnist.sh):
    python -m experiments.sample_classification --dataset MNIST --model LeNet \
        --checkpoint_path ./checkpoints/MNIST/LeNet_MNIST_0_params --num_samples 30 \
        --num_iterations 1000 --sample_batch_size 16 --macro_batch_size -1 \
        --sample_seed 0 --run_name mnist_samples

Saves ./checkpoints/posterior_samples/<dataset>/<model>/<run_name>_sample_seed_<seed>_params.pt
(the posterior samples, shape (num_samples, n_params)) and ..._metrics.pt.

Kept from the original:
  * the arguments and defaults; the training set is read in a fixed order
    (purp="sample"); --macro_batch_size -1 puts all 55,000 images in one
    chunk, so for MNIST every sweep goes over the whole training set
  * x_val = first validation batch, used only for the printed kernel check
  * alpha = --posthoc_precision (default 1.0) and use_optimal_alpha OFF,
    as in the released code
Added:
  * --use_optimal_alpha to use the closed-form alpha* instead (what the paper's
    Appendix C.3 says it does for MNIST/FMNIST)
  * --verbose, --device, --data_path, --num_workers
  * --train_samples: sample on a subset of the training data (small runs)
Removed: --data_sharding / --num_gpus (JAX multi-GPU), W&B logging.
"""
import argparse
import datetime
import os
import time

import torch

from src.data.all_datasets import get_dataloaders
from src.data.utils import get_output_dim, set_seed
from src.models import MODELS_DICT
from src.sampling.precompute_inv import vectorize_model
from src.sampling.projection_sampling import sample_projections_dataloader
from src.training import get_model_hyperparams

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", type=str, choices=["MNIST", "FMNIST"], default="MNIST")
parser.add_argument("--model", type=str, choices=["LeNet"], default="LeNet")
parser.add_argument("--checkpoint_path", type=str, default="./checkpoints/MNIST/LeNet_MNIST_0_params",
                    help="path of the trained model, without the .pt extension")
parser.add_argument("--run_name", default="Projection_Sampling", help="Fix the save file name.")
parser.add_argument("--num_samples", type=int, default=5)
parser.add_argument("--num_iterations", type=int, default=200)
parser.add_argument("--sample_seed", type=int, default=0)
parser.add_argument("--macro_batch_size", type=int, default=-1)
parser.add_argument("--sample_batch_size", type=int, default=32)
parser.add_argument("--posthoc_precision", type=float, default=1.0)
parser.add_argument("--use_optimal_alpha", action="store_true", default=False,
                    help="closed-form alpha* (Lemma 3.4) instead of --posthoc_precision")
parser.add_argument("--acceleration", action="store_true", default=False)
parser.add_argument("--checkpoint", type=str, default=None,
                    help="continue from saved posterior samples (path without .pt)")
parser.add_argument("--vmap_dim", type=int, default=5)
parser.add_argument("--verbose", action="store_true", default=False, help="print the kernel check every sweep")
parser.add_argument("--data_path", type=str, default="./data")
parser.add_argument("--num_workers", type=int, default=4)
parser.add_argument("--train_samples", default=None, type=int,
                    help="use a subset of this many training images (as in train_classification). "
                         "Use the same value and the same seed (--sample_seed = training --seed) "
                         "so the subset is the one the model was trained on.")
parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

if __name__ == "__main__":
    now_string = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    args = parser.parse_args()
    set_seed(args.sample_seed)
    device = args.device

    ###############
    ### dataset ###
    ###############
    dataset = args.dataset
    output_dim = get_output_dim(dataset)
    seed = args.sample_seed
    train_loader, val_loader, test_loader = get_dataloaders(
        dataset_name=dataset, train_batch_size=args.macro_batch_size, val_batch_size=args.sample_batch_size,
        data_path=args.data_path, seed=seed, purp="sample", num_workers=args.num_workers,
        n_samples=args.train_samples)
    x_val = next(iter(val_loader))["image"].to(device)

    #############
    ### model ###
    #############
    param_dict = torch.load(f"{args.checkpoint_path}.pt", map_location=device)
    model_hparams = get_model_hyperparams(output_dim, args.model)
    model = MODELS_DICT[args.model](**model_hparams).to(device)
    model.load_state_dict(param_dict["params"])
    model.eval()
    params_vec, model_fn_vec = vectorize_model(model)

    start_time = time.time()
    n_iterations = args.num_iterations
    n_samples = args.num_samples
    n_params = params_vec.numel()
    print("Number of parameters:", n_params)

    alpha = args.posthoc_precision
    if args.checkpoint is None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        eps = torch.randn(n_samples, n_params, generator=gen).to(device)
    else:
        # restart from earlier samples: eps = sample - theta_MAP (as the original does)
        eps = torch.load(f"{args.checkpoint}.pt", map_location=device)["posterior_samples"] - params_vec
        n_samples = eps.shape[0]

    posterior_samples, metrics = sample_projections_dataloader(
        model_fn_vec, params_vec, eps, alpha, train_loader, args.sample_batch_size, seed, output_dim,
        n_iterations, x_val, n_params, use_optimal_alpha=args.use_optimal_alpha,
        acceleration=args.acceleration, verbose=args.verbose, vmap_dim=args.vmap_dim)

    elapsed = time.time() - start_time
    print(f"Projection Sampling (for a {n_params} parameter model with {n_iterations} steps, "
          f"{n_samples} samples) took {elapsed:.5f} seconds")
    metrics.update({"train_samples": args.train_samples, "time": elapsed, "num_params": n_params, "num_samples": n_samples,
                    "num_iterations": n_iterations, "use_optimal_alpha": args.use_optimal_alpha})
    print("Metrics:", metrics)

    out_dir = f"./checkpoints/posterior_samples/{args.dataset}/{args.model}"
    os.makedirs(out_dir, exist_ok=True)
    save_name = f"{args.run_name}_sample_seed_{args.sample_seed}" if args.run_name else f"started_{now_string}"
    save_path = f"{out_dir}/{save_name}"
    torch.save({"posterior_samples": posterior_samples.cpu()}, f"{save_path}_params.pt")
    torch.save(metrics, f"{save_path}_metrics.pt")
    print(f"Saved {save_path}_params.pt")

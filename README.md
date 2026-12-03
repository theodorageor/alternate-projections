# projected-bayes (PyTorch port)

PyTorch port of [h-roy/projected-bayes](https://github.com/h-roy/projected-bayes), the code for
*Bayes without Underfitting: Fully Correlated Deep Learning Posteriors via Alternating Projections*.
The layout and file names follow the original repository.

Requires PyTorch >= 2.0 (uses `torch.func`), torchvision, scikit-learn, matplotlib, tqdm.
Run every command from this folder (the one containing `src/` and `experiments/`).

## Toy regression (Figure 4)

```
python -m src.training.train_fc
python -m experiments.in_between_uncertainty
```

## MNIST / FMNIST with LeNet (Tables 2-3, Fig. 6)

```
# 1. train the MAP network  -> ./checkpoints/MNIST/LeNet_MNIST_0_params.pt
python -m experiments.train_classification --model LeNet --dataset MNIST --trainer lenet --run_name MNIST --seed 0 --data_path <data folder>

# 2. sample the projected posterior  -> ./checkpoints/posterior_samples/MNIST/LeNet/mnist_samples_sample_seed_0_params.pt
#    (settings from the original bash/sampler_lenet_mnist.sh; add --use_optimal_alpha for the paper's alpha*)
python -m experiments.sample_classification --dataset MNIST --model LeNet --checkpoint_path ./checkpoints/MNIST/LeNet_MNIST_0_params \
    --num_samples 30 --num_iterations 1000 --sample_batch_size 16 --macro_batch_size -1 --sample_seed 0 --run_name mnist_samples \
    --vmap_dim 30 --data_path <data folder>

# 3. evaluate: OOD detection (Table 3) and rotated MNIST (Fig. 6; angle 0 gives the Table 2 metrics)
python -m experiments.ood_metrics --dataset MNIST --model LeNet --posterior_type Projection --experiment MNIST-OOD \
    --parameter_path ./checkpoints/MNIST/LeNet_MNIST_0_params \
    --posterior_path ./checkpoints/posterior_samples/MNIST/LeNet/mnist_samples_sample_seed_0_params --data_path <data folder>
python -m experiments.ood_metrics ... --experiment R-MNIST
python -m experiments.ood_metrics ... --posterior_type MAP          # MAP baseline
```

### Small version (minutes instead of hours)

Same pipeline on 10,000 training images, 100 sweeps and 10 samples. Use the same
`--train_samples` and the same seed (`--seed` in training = `--sample_seed` in sampling),
so sampling uses exactly the images the model was trained on.

```
python -m experiments.train_classification --model LeNet --dataset MNIST --trainer lenet --run_name MNISTsmall --seed 0 --train_samples 10000
python -m experiments.sample_classification --dataset MNIST --model LeNet --checkpoint_path ./checkpoints/MNISTsmall/LeNet_MNIST_0_params \
    --num_samples 10 --num_iterations 100 --sample_batch_size 16 --macro_batch_size -1 --sample_seed 0 --run_name mnist_small \
    --train_samples 10000 --vmap_dim 10 --verbose
python -m experiments.ood_metrics --dataset MNIST --model LeNet --posterior_type Projection --experiment MNIST-OOD \
    --parameter_path ./checkpoints/MNISTsmall/LeNet_MNIST_0_params \
    --posterior_path ./checkpoints/posterior_samples/MNIST/LeNet/mnist_small_sample_seed_0_params --run_name small
python -m experiments.ood_metrics --dataset MNIST --model LeNet --posterior_type MAP --experiment MNIST-OOD \
    --parameter_path ./checkpoints/MNISTsmall/LeNet_MNIST_0_params --run_name small
```

The evaluation always uses the full test sets (500 images per class), whatever `--train_samples` was.

`--vmap_dim` = how many samples are projected at once (original default 5). On a GPU, 30 projects all
samples together and is several times faster per sample.

## Differences from the original

Each file's docstring lists what was kept and changed. The main points:

* Flat parameter vectors and `torch.func` (jvp / vjp / vmap) replace JAX pytrees and transforms.
* Checkpoints are `.pt` files; W&B logging is optional.
* Fixed in `src/ood_functions/metrics.py`: Brier/ECE/MCE on rotated datasets used labels re-read from a
  shuffled loader (mismatched with the predictions); NumPy 2 incompatibility in `get_calib`.
* Not ported yet: loss-projected posterior, CIFAR/SVHN/ImageNet/CelebA, VAEs, baselines other than those
  in the toy experiment.

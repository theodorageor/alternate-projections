#!/bin/sh
### Small MNIST run: train LeNet on 10,000 images, sample the projected
### posterior (100 sweeps, 10 samples), evaluate Projection and MAP.
### Submit from the project folder:   mkdir -p logs && bsub < bash/small_mnist.sh
### ------------- queue (general GPU queue; check yours with `bqueues`) -------------
#BSUB -q gpuv100
### ------------- GPU ----------------
#BSUB -gpu "num=1:mode=exclusive_process"
### ------------- job name ----------------
#BSUB -J small_mnist
### ------------- cores and memory ----------------
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=8GB]"
### ------------- wall-clock time ----------------
#BSUB -W 1:00
### ------------- output and error logs (the logs/ folder must exist) -------------
#BSUB -o logs/small_mnist_%J.out
#BSUB -e logs/small_mnist_%J.err

set -e                                   # stop at the first command that fails

module load python3/3.11.9
source ~/venvs/altproj/bin/activate
cd ~/alternate-projections

nvidia-smi
python -c "import torch; print('torch', torch.__version__, '| GPU available:', torch.cuda.is_available())"

# 1. train the MAP network on 10,000 images
python -m experiments.train_classification --model LeNet --dataset MNIST --trainer lenet \
    --run_name MNISTsmall --seed 0 --train_samples 10000

# 2. sample the projected posterior on the same 10,000 images
python -m experiments.sample_classification --dataset MNIST --model LeNet \
    --checkpoint_path ./checkpoints/MNISTsmall/LeNet_MNIST_0_params \
    --num_samples 10 --num_iterations 100 --sample_batch_size 16 --macro_batch_size -1 \
    --sample_seed 0 --run_name mnist_small --train_samples 10000 --vmap_dim 10 --verbose

# 3. evaluate: OOD detection (MNIST vs FMNIST/KMNIST/EMNIST), projected posterior and MAP
python -m experiments.ood_metrics --dataset MNIST --model LeNet --posterior_type Projection \
    --experiment MNIST-OOD --parameter_path ./checkpoints/MNISTsmall/LeNet_MNIST_0_params \
    --posterior_path ./checkpoints/posterior_samples/MNIST/LeNet/mnist_small_sample_seed_0_params \
    --run_name small
python -m experiments.ood_metrics --dataset MNIST --model LeNet --posterior_type MAP \
    --experiment MNIST-OOD --parameter_path ./checkpoints/MNISTsmall/LeNet_MNIST_0_params \
    --run_name small

# 4. rotated MNIST (calibration under distribution shift; angle 0 = in-distribution metrics)
python -m experiments.ood_metrics --dataset MNIST --model LeNet --posterior_type Projection \
    --experiment R-MNIST --parameter_path ./checkpoints/MNISTsmall/LeNet_MNIST_0_params \
    --posterior_path ./checkpoints/posterior_samples/MNIST/LeNet/mnist_small_sample_seed_0_params \
    --run_name small
python -m experiments.ood_metrics --dataset MNIST --model LeNet --posterior_type MAP \
    --experiment R-MNIST --parameter_path ./checkpoints/MNISTsmall/LeNet_MNIST_0_params \
    --run_name small

echo "All done"

# pLEM — Langevin Expectation Maximization with perturbations

Codebase for training and evaluating pLEM on medical imaging data (CT, PET, MRI).

## Project Structure

```
plem/
├── config.py      # CLI argument parsing, mode configurations, path helpers
├── data.py        # Dataset class
├── models.py      # DNN model for pLEM
├── train.py       # Training script with early stopping
├── test.py        # Test script for single checkpoint evaluation
├── README.md      # This file
└── requirements.txt
```

## Environment

This codebase requires **Python 3.10** or higher. We recommend using a Conda environment:

```bash
conda create -n plem python=3.10
conda activate plem
pip install -r requirements.txt
```

## Data Preparation

Pre-processed low-quality and high-quality image slices are saved on disk as `.npy` files for each modality.

Organize your data as follows (where `<mode>` is either `ct`, `mri`, or `pet`):

```
./data/<mode>/
├── train/
│   └── lq/
│       ├── 0.npy
│       ├── 1.npy
│       └── ...
├── valid/
│   ├── lq/
│   │   └── ...
│   └── hq/
│       └── ...
└── test/
    ├── lq/
    │   └── ...
    └── hq/
        └── ...
```

Default data paths are configured to `./data/` in `config.py`. Override with `--data_path`.

## Quick Start

### Training

```bash
# Train on CT data with default settings
python train.py --mode ct --epoch_num 2000

# Train with a custom save path and learning rate
python train.py --mode ct --lr 1e-4 --save_path ./runs/my_experiment

# Train on MRI data
python train.py --mode mri --epoch_num 1000 --patience 15

# Resume training from a checkpoint
python train.py --mode ct --resume_epoch 500 --save_path ./runs/my_experiment
```

Training automatically:
- Validates after each epoch and saves `model_best.ckpt` based on smoothed validation loss.
- Stops early if validation loss (smoothed) increases for `--patience` consecutive epochs.
- Logs train and validation losses to text files.

### Testing

```bash
# Evaluate the best model
python test.py --model_path ./runs/my_experiment/model_best.ckpt --mode ct
```

## Key Arguments

### Training (`train.py`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--mode` | `ct` | Modality: `ct`, `mri`, `pet` |
| `--batch_size` | `1` | Training batch size |
| `--epoch_num` | `2000` | Maximum training epochs |
| `--lr` | `1e-5` | Learning rate |
| `--optimizer` | `adam` | Optimizer (`adam` or `sgd`) |
| `--patience` | `15` | Early stopping patience |
| `--smooth_window` | `5` | Window for validation loss smoothing |
| `--pert_in` | `True` | Enable input perturbation A |
| `--pert_lat` | `True` | Enable latent perturbation B |
| `--pert_out` | `True` | Enable output perturbation C |
| `--delta_im` | `0.05 0.001 5.0` | Langevin update parameters for perturbations A, C [alpha, epsilon, L] |
| `--delta_lat` | `0.05 0.001 5.0` | Langevin update parameters for perturbation B [beta, epsilon, L] |

### Testing (`test.py`)

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_path` | *(required)* | Path to saved model checkpoint |
| `--mode` | `ct` | Modality |



"""
PLEM Configuration — CLI argument parsing, mode-specific settings, and path construction.
"""

import argparse
import os


def str2bool(v):
    """Parse boolean values from command-line strings."""
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


# ── Mode-specific configuration ──────────────────────────────────────────────

MODE_CONFIGS = {
    'ct': {
        'image_size': 512,
        'data_path': './data/',
    },
    'mri': {
        'image_size': 320,
        'data_path': './data/',
    },
    'pet': {
        'image_size': 256,
        'data_path': './data/',
    },
}

for mode, cfg in MODE_CONFIGS.items():
    img_size = cfg['image_size']
    base_size = max(img_size) if isinstance(img_size, tuple) else img_size
    cfg['spatial_sizes'] = [base_size // (2**i) for i in range(5, 0, -1)]
    cfg['latent_size'] = sum(s * s for s in cfg['spatial_sizes'])


def get_mode_config(mode):
    """Return the configuration dict for a given imaging mode.

    Args:
        mode: One of 'ct', 'mri', 'pet'.

    Returns:
        dict with keys: image_size, latent_size, spatial_sizes,
        data_path.
    """
    if mode not in MODE_CONFIGS:
        raise ValueError(f"Unknown mode '{mode}'. Choose from: {list(MODE_CONFIGS.keys())}")
    return MODE_CONFIGS[mode]


# ── Argument parsing ─────────────────────────────────────────────────────────

def parse_train_args():
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description='Train a PLEM model.')

    # Data
    parser.add_argument('--mode', type=str, default='ct',
                        choices=['ct', 'mri', 'pet'],
                        help='Imaging modality.')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Override default data directory for this mode.')

    # Training
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--epoch_num', type=int, default=2000,
                        help='Maximum number of training epochs.')
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='Learning rate.')
    parser.add_argument('--optimizer', type=str, default='adam',
                        choices=['adam', 'sgd'], help='Optimizer.')
    parser.add_argument('--resume_epoch', type=int, default=0,
                        help='Resume training from this epoch checkpoint.')
    parser.add_argument('--device', type=str, default='cuda')

    # Stochastic perturbations
    parser.add_argument('--pert_in', type=str2bool, default=True,
                        help='Enable input-space adversarial perturbation (a).')
    parser.add_argument('--pert_lat', type=str2bool, default=True,
                        help='Enable latent-space adversarial perturbation (b).')
    parser.add_argument('--pert_out', type=str2bool, default=True,
                        help='Enable output-space adversarial perturbation (c).')
    parser.add_argument('--delta_im', type=float, nargs=3,
                        default=[0.05, 0.001, 5.0],
                        metavar=('ALPHA', 'EPSILON', 'L'),
                        help='Input perturbation: [alpha, epsilon, L].')
    parser.add_argument('--delta_lat', type=float, nargs=3,
                        default=[0.05, 0.001, 5.0],
                        metavar=('BETA', 'EPSILON', 'L'),
                        help='Latent perturbation: [beta, epsilon, L].')

    # Early stopping
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience (number of epochs without improvement).')
    parser.add_argument('--smooth_window', type=int, default=5,
                        help='Window size for smoothing validation loss.')

    # Output
    parser.add_argument('--save_path', type=str, default='',
                        help='Directory to save checkpoints & logs. Auto-generated if empty.')

    return parser.parse_args()


def parse_test_args():
    """Parse command-line arguments for testing."""
    parser = argparse.ArgumentParser(description='Evaluate a trained PLEM model.')

    parser.add_argument('--mode', type=str, default='ct',
                        choices=['ct', 'mri', 'pet'],
                        help='Imaging modality.')

    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the saved model checkpoint (.ckpt).')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Override default data directory.')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='',
                        help='Directory to save results. Defaults to model directory.')

    return parser.parse_args()


# ── Path helpers ─────────────────────────────────────────────────────────────

def build_save_path(args):
    """Construct and create the output directory for training.

    If args.save_path is empty, sets it to ./results/<args.mode>.
    Creates the directory if it doesn't exist.

    Args:
        args: Parsed training arguments.

    Returns:
        Updated args with save_path set.
    """
    if not args.save_path:
        args.save_path = f"./results/{args.mode}"

    os.makedirs(args.save_path, exist_ok=True)
    print(f'Save path: {args.save_path}')
    return args

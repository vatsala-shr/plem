"""
PLEM Testing Script — Evaluate a single trained PLEM model checkpoint and save predictions.

Usage:
    python test.py --model_path ./runs/ct_experiment/model_best.ckpt --mode ct
    python test.py --model_path ./runs/mri_run/model_best.ckpt --mode mri

See `python test.py --help` for all options.
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import parse_test_args, get_mode_config
from data import load_data
from models import PLEMModel


random.seed(0)


def infer_and_save(args, model, test_dataloader, output_dir):
    """Run inference on the test set and save predictions as .npy files.

    Args:
        args: Parsed test arguments.
        model: PLEMModel in eval mode.
        test_dataloader: DataLoader for test data.
        output_dir: Directory to save the .npy files.
    """
    os.makedirs(output_dir, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for i, data in enumerate(tqdm(test_dataloader, desc='Inferring')):
            lq = data[0]

            if torch.cuda.is_available():
                lq = lq.to(args.device)

            # Forward pass (eval mode returns reconstructed image)
            pred = model(lq)

            # Convert to numpy and save
            pred_np = pred.cpu().numpy()
            save_path = os.path.join(output_dir, f"{i}.npy")
            np.save(save_path, pred_np)


def main():
    args = parse_test_args()

    # Determine output directory
    output_dir = args.output_dir if args.output_dir else os.path.dirname(args.model_path)
    output_dir = os.path.join(output_dir, "slices")

    # Load data (only need test set)
    _, _, test_data = load_data(args)
    test_dataloader = DataLoader(test_data, batch_size=1, shuffle=False, num_workers=8)

    # Create and load model
    model = PLEMModel(mode=args.mode, device=args.device)
    model.load_state_dict(torch.load(args.model_path, map_location='cpu'))
    print(f'Loaded model from: {args.model_path}')

    if torch.cuda.is_available():
        model = model.to(args.device)

    # Evaluate and save
    infer_and_save(args, model, test_dataloader, output_dir)
    print(f'\nPredictions successfully saved to: {output_dir}')


if __name__ == '__main__':
    main()

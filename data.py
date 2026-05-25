"""
PLEM Data Loading — Dataset class for loading .npy slices.
"""

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset

from config import get_mode_config


class PLEMDataset(Dataset):
    """Dataset for PLEM training and evaluation using .npy slices.

    Each sample contains a low-quality (noisy) image and for test/validation sets, a high-quality
    (reference) image. During training, the dataset additionally stores and updates
    learnable variables (h, a, b, c) per sample.

    Args:
        data_path: Base data directory (e.g., './data/').
        mode: Imaging modality ('ct', 'mri', 'pet').
        split: 'train', 'valid', or 'test'.
        store_perturbations: If True, initialize and store h, a, b, c.
        delta_im: [alpha, epsilon, L] for input/output perturbations.
        delta_lat: [beta, epsilon, L] for latent perturbation.
    """

    def __init__(self, data_path, mode, split='train', store_perturbations=False,
                 delta_im=None, delta_lat=None):
        self.mode = mode
        self.split = split
        self.store_perturbations = store_perturbations
        
        split_dir = os.path.join(data_path, mode, split)
        self.lq_files = sorted(glob.glob(os.path.join(split_dir, 'lq', '*.npy')))
        
        if not self.lq_files:
            print(f"Warning: No .npy files found in {os.path.join(split_dir, 'lq')}")

        if split != 'train':
            self.hq_files = sorted(glob.glob(os.path.join(split_dir, 'hq', '*.npy')))
        else:
            self.hq_files = []

        if store_perturbations:
            cfg = get_mode_config(mode)
            image_size = cfg['image_size']
            latent_size = cfg['latent_size']
            n = len(self.lq_files)

            # Latent vector h: randomly initialized in [0, 1]
            self.h = torch.rand((n, 1, latent_size))

            # Latent perturbation b: initialized from clipped Gaussian
            lat_range = delta_lat[0] if delta_lat else 0.05
            self.b = (torch.randn((n, 1, latent_size)) * (lat_range / 3)).clamp(-lat_range, lat_range)

            # Input / output perturbations a, c: shape depends on mode
            in_range = delta_im[0] if delta_im else 0.05
            self.a = (torch.randn((n, 1, image_size, image_size)) * (in_range / 3)).clamp(-in_range, in_range)
            self.c = (torch.randn((n, 1, image_size, image_size)) * (in_range / 3)).clamp(-in_range, in_range)

    def __len__(self):
        return len(self.lq_files)

    def __getitem__(self, idx):
        # Load arrays from disk
        lq_img = np.load(self.lq_files[idx]).astype('float32')

        # Add channel dimension if necessary
        if lq_img.ndim == 2:
            lq_img = np.expand_dims(lq_img, 0)
        
        if self.hq_files:
            hq_img = np.load(self.hq_files[idx]).astype('float32')
            if hq_img.ndim == 2:
                hq_img = np.expand_dims(hq_img, 0)
        else:
            hq_img = 0  # Dummy value for tuple unpacking during training

        if self.store_perturbations:
            return (lq_img, self.h[idx], self.a[idx], self.b[idx],
                    self.c[idx], hq_img, idx)
        else:
            return (lq_img, hq_img, idx)

    # ── Variable update methods (called during training) ─────────────

    def update_h(self, h, idx):
        """Update latent vectors for samples at given indices."""
        self.h[idx] = h.cpu().data

    def update_a(self, a, idx):
        """Update input perturbations."""
        self.a[idx] = a.cpu().data

    def update_b(self, b, idx):
        """Update latent perturbations."""
        self.b[idx] = b.cpu().data

    def update_c(self, c, idx):
        """Update output perturbations."""
        self.c[idx] = c.cpu().data


def load_data(args):
    """Create train / validation / test datasets.

    Args:
        args: Parsed arguments (needs .mode, and optionally
              .data_path, .delta_im, .delta_lat).

    Returns:
        (train_dataset, valid_dataset, test_dataset) — PLEMDataset objects.
    """
    cfg = get_mode_config(args.mode)
    data_path = getattr(args, 'data_path', None) or cfg['data_path']

    delta_im = getattr(args, 'delta_im', None)
    delta_lat = getattr(args, 'delta_lat', None)

    train_dataset = PLEMDataset(data_path, args.mode, split='train',
                                store_perturbations=True,
                                delta_im=delta_im, delta_lat=delta_lat)
    valid_dataset = PLEMDataset(data_path, args.mode, split='valid')
    test_dataset  = PLEMDataset(data_path, args.mode, split='test')

    print(f'Data samples — train: {len(train_dataset)}, valid: {len(valid_dataset)}, test: {len(test_dataset)}')

    return train_dataset, valid_dataset, test_dataset

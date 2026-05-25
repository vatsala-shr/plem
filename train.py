"""
PLEM Training Script — Train the PLEM model with Langevin dynamics and
adversarial perturbations, with early stopping based on validation loss.

Usage:
    python train.py --mode ct --epoch_num 200 --save_path ./runs/ct_experiment
    python train.py --mode mri --lr 1e-4 --patience 15

See `python train.py --help` for all options.
"""

import random
import numpy as np
import torch
from itertools import chain
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import parse_train_args, build_save_path, get_mode_config
from data import load_data
from models import PLEMModel

random.seed(0)
torch.manual_seed(0)
np.random.seed(0)


# ── Training helpers ─────────────────────────────────────────────────────────

def running_average(values, window=5):
    """Compute a running average with edge-aware smoothing.

    Args:
        values: List or 1D array of values.
        window: Size of the averaging window.

    Returns:
        Smoothed numpy array of the same length.
    """
    arr = np.array(values, dtype=float)
    kernel = np.ones(window) / window
    smoothed = np.convolve(arr, kernel, mode='same')
    # Fix edge effects
    for i in range(window // 2):
        smoothed[i] = np.mean(arr[:i + window // 2 + 1])
        smoothed[-(i + 1)] = np.mean(arr[-(i + window // 2 + 1):])
    return smoothed


def optimize_perturbations(model, lq, h, a, b, c, args):
    """Run Langevin dynamics to update perturbation variables h, a, b, c.

    This is the inner optimization loop of PLEM: perturbations are updated
    to maximize the probability before the model parameters are updated to
    minimize it.

    Args:
        model: PLEMModel in training mode.
        lq: Low-quality input images (batch, C, H, W).
        h, a, b, c: Current perturbation tensors (with requires_grad=True).
        args: Training arguments.

    Returns:
        Updated (h, a, b, c) tensors.
    """
    # Optimize h (latent vector) via Langevin dynamics
    for _ in range(int(args.delta_lat[2])):
        h.retain_grad()
        loss = (model.encoder_loss(lq, h, a.detach(), b.detach()) \
             + model.decoder_loss(lq, lq, h, a.detach(), b.detach(), c.detach())).sum()
        loss.backward(retain_graph=True)

        h.data = h - args.delta_lat[1] * h.grad.detach() \
                 + np.sqrt(2 * args.delta_lat[1]) * torch.randn_like(h)
        h.grad.zero_()

    # Optimize a (input perturbation)
    if args.pert_in:
        for _ in range(int(args.delta_im[2])):
            a.retain_grad()
            loss = model.encoder_loss(lq, h.detach(), a, b.detach()).sum()
            loss.backward(retain_graph=True)

            a.data = a + args.delta_im[1] * a.grad.detach().sign() \
                     + torch.sqrt(2 * args.delta_im[1] / torch.norm(a.grad).detach()) * torch.randn_like(a)
            a.data = a.clamp(-args.delta_im[0], args.delta_im[0])
            a.grad.zero_()

    # Optimize b (latent perturbation)
    if args.pert_lat:
        for _ in range(int(args.delta_lat[2])):
            b.retain_grad()
            loss = (model.encoder_loss(lq, h.detach(), a.detach(), b) \
                 + model.decoder_loss(lq, lq, h.detach(), a.detach(), b, c.detach())).sum()
            loss.backward(retain_graph=True)

            b.data = b + args.delta_lat[1] * b.grad.detach().sign() \
                     + torch.sqrt(2 * args.delta_lat[1] / torch.norm(b.grad).detach()) * torch.randn_like(b)
            b.data = b.clamp(-args.delta_lat[0], args.delta_lat[0])
            b.grad.zero_()

    # Optimize c (output perturbation)
    if args.pert_out:
        for _ in range(int(args.delta_im[2])):
            c.retain_grad()
            loss = model.decoder_loss(lq, lq, h.detach(), a.detach(), b.detach(), c)
            loss.backward(retain_graph=True)

            c.data = c + args.delta_im[1] * c.grad.detach().sign() \
                     + torch.sqrt(2 * args.delta_im[1] / torch.norm(c.grad).detach()) * torch.randn_like(c)
            c.data = c.clamp(-args.delta_im[0], args.delta_im[0])
            c.grad.zero_()

    return h, a, b, c


def train_one_epoch(model, train_dataloader, train_data, optimizer, args):
    """Train for one epoch.

    Args:
        model: PLEMModel in training mode.
        train_dataloader: DataLoader yielding training batches.
        train_data: The underlying PLEMDataset (to store updated perturbations).
        optimizer: Torch optimizer.
        args: Training arguments.

    Returns:
        Average training loss for the epoch.
    """
    model.train()
    epoch_losses = []

    for data in train_dataloader:
        lq, h_val, a_val, b_val, c_val, _, idx = data

        # Create gradient-tracking copies of perturbation variables
        h = torch.rand_like(h_val, requires_grad=True)
        h.data = h_val
        a = torch.rand_like(a_val, requires_grad=True)
        a.data = a_val
        b = torch.rand_like(b_val, requires_grad=True)
        b.data = b_val
        c = torch.rand_like(c_val, requires_grad=True)
        c.data = c_val

        if torch.cuda.is_available():
            lq = lq.to(args.device)
            h = h.to(args.device)
            a = a.to(args.device)
            b = b.to(args.device)
            c = c.to(args.device)

        # Inner loop: optimize perturbations (maximize probability)
        h, a, b, c = optimize_perturbations(model, lq, h, a, b, c, args)

        # Store updated perturbations in dataset
        train_data.update_h(h, idx)
        if args.pert_in:
            train_data.update_a(a, idx)
        if args.pert_lat:
            train_data.update_b(b, idx)
        if args.pert_out:
            train_data.update_c(c, idx)

        # Outer step: update model parameters (minimize probability)
        loss = model(lq, lq,
                     h=h.detach(),
                     a=a.detach() if args.pert_in else None,
                     b=b.detach() if args.pert_lat else None,
                     c=c.detach() if args.pert_out else None).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_losses.append(loss.item())

    return np.mean(epoch_losses)


def validate(model, valid_dataloader, args):
    """Compute validation loss using the reference-based strategy.

    This uses the high-quality reference image as the target in the decoder
    loss. Perturbations a, b, c are set to zero in this phase.

    Args:
        model: PLEMModel.
        valid_dataloader: DataLoader for validation data.
        args: Training arguments.

    Returns:
        Average validation loss.
    """
    val_losses = []
    for data in valid_dataloader:
        lq = data[0]
        ref = data[1]

        if torch.cuda.is_available():
            lq = lq.to(args.device)
            ref = ref.to(args.device)

        # Get encoder mean (no perturbations)
        model.eval()
        with torch.no_grad():
            h = model.encode(lq)
            h = h.unsqueeze(1)
        model.train()

        # Compute loss using reference as decoder target
        val_loss = (model.encoder_loss(lq, h.detach(), None, None) \
                 + model.decoder_loss(lq, ref, h.detach(), None, None, None)).sum()
        val_losses.append(val_loss.item())

    return np.mean(val_losses)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_train_args()
    args = build_save_path(args)

    # Load data
    train_data, valid_data, _ = load_data(args)
    train_dataloader = DataLoader(train_data, batch_size=args.batch_size,
                                  shuffle=True, num_workers=8)
    valid_dataloader = DataLoader(valid_data, batch_size=1,
                                  shuffle=False, num_workers=8)

    # Create model
    model = PLEMModel(mode=args.mode, device=args.device)

    # Resume from checkpoint if requested
    if args.resume_epoch > 0:
        ckpt_path = f'{args.save_path}/model_{args.resume_epoch}.ckpt'
        model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
        print(f'Resumed from epoch {args.resume_epoch}')

    if torch.cuda.is_available():
        model = model.to(args.device)

    # Optimizer
    if args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # ── Training loop with early stopping ────────────────────────────────
    val_loss_history = []
    best_val_loss = float('inf')
    epochs_without_improvement = 0

    for epoch in tqdm(range(args.resume_epoch, args.epoch_num), desc='Training'):
        model.current_epoch = epoch
        # Train
        train_loss = train_one_epoch(model, train_dataloader, train_data,
                                     optimizer, args)

        # Save epoch checkpoint
        torch.save(model.state_dict(),
                   f'{args.save_path}/model_{epoch + 1}.ckpt')

        # Validate
        val_loss = validate(model, valid_dataloader, args)
        val_loss_history.append(val_loss)

        print(f'\nEpoch {epoch + 1}: train_loss={train_loss:.6f}, '
              f'val_loss={val_loss:.6f}')

        # Log losses
        with open(f'{args.save_path}/train_loss.txt', 'a') as f:
            f.write(f'{epoch + 1}: {train_loss:.6f}\n')
        with open(f'{args.save_path}/valid_loss.txt', 'a') as f:
            f.write(f'{epoch + 1}: {val_loss:.6f}\n')

        # Smoothed validation loss
        smoothed = running_average(val_loss_history, window=args.smooth_window)
        with open(f'{args.save_path}/valid_loss_smooth.txt', 'w') as f:
            for ep_i, sv in enumerate(smoothed):
                f.write(f'{ep_i + 1 + args.resume_epoch}: {sv:.6f}\n')

        current_smooth = smoothed[-1]

        # Track best model
        if current_smooth < best_val_loss:
            best_val_loss = current_smooth
            epochs_without_improvement = 0
            torch.save(model.state_dict(),
                       f'{args.save_path}/model_best.ckpt')
            print(f'New best model saved.')
        else:
            epochs_without_improvement += 1
            print(f'No improvement for {epochs_without_improvement}/{args.patience} epochs')

        # Early stopping check
        if epochs_without_improvement >= args.patience and epoch >= 50:
            print(f'\nEarly stopping at epoch {epoch + 1}.')
            break

    print(f'\nTraining complete. Best model saved to: {args.save_path}/model_best.ckpt')


if __name__ == '__main__':
    main()

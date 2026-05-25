"""
pLEM Model 
"""

import torch
import torch.nn as nn
import numpy as np

from config import get_mode_config


class PLEMModel(nn.Module):
    """pLEM encoder-decoder model.

    Args:
        mode: Imaging modality — determines spatial sizes.
              One of 'ct', 'mri', 'pet'.
        device: Torch device string ('cuda' or 'cpu').
    """

    def __init__(self, mode='ct', device='cuda'):
        super().__init__()
        cn = [48, 96, 144, 64, 32]

        cfg = get_mode_config(mode)
        self.sz1 = np.array(cfg['spatial_sizes'])    # e.g. [16,32,64,128,256]
        self.sz2 = np.cumsum(np.square(self.sz1))    # cumulative latent sizes
        self.device = device

        # ── Encoder layers ───────────────────────────────────────────────
        self.enc_conv_in = nn.Conv2d(1, cn[0], 3, padding=1, padding_mode='reflect')
        self.enc_convs = nn.ModuleList([
            nn.Conv2d(cn[0], cn[0], 3, padding=1, padding_mode='reflect')
            for _ in range(5)
        ])
        self.pool = nn.MaxPool2d(2)

        # Multi-scale bottleneck: (μ, σ) at 5 resolutions
        self.bn_mu_convs = nn.ModuleList([
            nn.Conv2d(cn[0], 1, 3, padding=1, padding_mode='reflect')
            for _ in range(5)
        ])
        self.bn_sg_convs = nn.ModuleList([
            nn.Conv2d(cn[0], 1, 3, padding=1, padding_mode='reflect')
            for _ in range(5)
        ])

        # ── Decoder layers ───────────────────────────────────────────────
        # Latent-to-feature projections at each scale
        self.dec_lat_convs = nn.ModuleList([
            nn.Conv2d(1, cn[0], 3, padding=1, padding_mode='reflect')
            for _ in range(5)
        ])

        # Upsampling path
        self.dec_upsample_first = nn.ConvTranspose2d(cn[0], cn[0], 3, stride=2,
                                                     padding=1, output_padding=1)
        self.dec_conv_pairs = nn.ModuleList()  # (conv_merge, conv_refine)
        self.dec_upsamples = nn.ModuleList()
        for i in range(4):
            merge_in = cn[2] if i > 0 else cn[1]
            self.dec_conv_pairs.append(nn.ModuleList([
                nn.Conv2d(cn[1] if i == 0 else cn[2], cn[1], 3, padding=1, padding_mode='reflect'),
                nn.Conv2d(cn[1], cn[1], 3, padding=1, padding_mode='reflect'),
            ]))
            self.dec_upsamples.append(
                nn.ConvTranspose2d(cn[1], cn[1], 3, stride=2, padding=1, output_padding=1)
            )

        # Final layers (after concatenation with input image)
        self.dec_conv_final1 = nn.Conv2d(cn[1] + 1, cn[3], 3, padding=1, padding_mode='reflect')
        self.dec_conv_final2 = nn.Conv2d(cn[3], cn[4], 3, padding=1, padding_mode='reflect')
        self.dec_conv_out = nn.Conv2d(cn[4], 1, 3, padding=1, padding_mode='reflect')

        # ── Activations & loss ───────────────────────────────────────────
        self.leaky_relu = nn.LeakyReLU(0.1, True)
        self.sigmoid = nn.Sigmoid()
        self.mse = nn.MSELoss()

    # ── Encoder ──────────────────────────────────────────────────────────

    def _encode(self, x):
        """Run encoder, returning multi-scale feature maps.

        Returns:
            List of 5 feature maps at decreasing spatial resolutions.
        """
        features = []
        out = self.leaky_relu(self.enc_conv_in(x))
        for conv in self.enc_convs:
            out = self.leaky_relu(conv(out))
            out = self.pool(out)
            features.append(out)
        return features

    def _bottleneck_encode(self, features):
        """Compute multi-scale (μ, σ) from encoder features.

        Returns:
            (mu, sigma) — each of shape (batch, latent_size).
        """
        mus, sgs = [], []
        # features[4] is finest, features[0] is coarsest
        reordered = [features[4], features[3], features[2], features[1], features[0]]
        for feat, mu_conv, sg_conv in zip(reordered, self.bn_mu_convs, self.bn_sg_convs):
            mus.append(self.sigmoid(mu_conv(feat)).flatten(start_dim=1))
            sgs.append(self.sigmoid(sg_conv(feat)).flatten(start_dim=1))
        mu = torch.cat(mus, dim=1)
        sg = torch.cat(sgs, dim=1)
        return mu, sg

    def encode(self, x):
        """Encode an image and return the latent mean μ.

        Args:
            x: Input image tensor (batch, C, H, W).

        Returns:
            mu: Latent mean vector (batch, latent_size).
        """
        features = self._encode(x)
        mu, _ = self._bottleneck_encode(features)
        return mu

    # ── Decoder ──────────────────────────────────────────────────────────

    def _decode_from_latent(self, h_vec, x_input):
        """Decode a single latent vector into an image.

        Args:
            h_vec: Latent vector for one sample, shape (1, latent_size).
            x_input: Corresponding input image, shape (1, C, H, W).

        Returns:
            Reconstructed image, shape (1, C, H, W).
        """
        # Split latent vector into multi-scale feature maps
        lat_features = []
        for i in range(5):
            start = 0 if i == 0 else int(self.sz2[i - 1])
            end = int(self.sz2[i])
            s = int(self.sz1[i])
            feat = self.dec_lat_convs[i](h_vec[:, start:end].view(1, 1, s, s))
            lat_features.append(feat)

        # Upsample path: coarsest → finest
        out = self.dec_upsample_first(lat_features[0])
        for i in range(4):
            out = torch.cat([out, lat_features[i + 1]], dim=1)
            merge_conv, refine_conv = self.dec_conv_pairs[i]
            out = self.leaky_relu(merge_conv(out))
            out = self.leaky_relu(refine_conv(out))
            out = self.dec_upsamples[i](out)

        # Concatenate with input image and produce output
        out = torch.cat([out, x_input], dim=1)
        out = self.leaky_relu(self.dec_conv_final1(out))
        out = self.leaky_relu(self.dec_conv_final2(out))
        out = self.sigmoid(self.dec_conv_out(out))
        return out

    def decode(self, h, x):
        """Decode latent vector(s) into reconstructed image(s).

        Args:
            h: Latent vectors (batch, latent_size) or (batch, 1, latent_size).
            x: Input images (batch, C, H, W).

        Returns:
            Reconstructed images (batch, C, H, W).
        """
        if h.dim() == 3:
            h = h.squeeze(1)   # (batch, 1, latent_size) → (batch, latent_size)
        outputs = []
        for i in range(h.shape[0]):
            outputs.append(self._decode_from_latent(h[i:i+1], x[i:i+1]))
        return torch.cat(outputs, dim=0)

    # ── Forward ──────────────────────────────────────────────────────────

    def forward(self, x, target=None, h=None, a=None, b=None, c=None):
        """Forward pass for training (returns loss) or eval (returns image).

        Args:
            x: Input image.
            target: Reference image (training).
            h: Latent vector (training).
            a, b, c: Optional perturbations.

        Returns:
            Scalar loss (training) or reconstructed image (eval).
        """
        if self.training:
            x_enc = x + a if a is not None else x
            h_pert = h + b if b is not None else h
            target_pert = target + c if c is not None else target

            # Encoder loss
            features = self._encode(x_enc)
            mu, sg = self._bottleneck_encode(features)
            if h_pert.dim() == 3:
                h_flat = h_pert.squeeze(1)
            else:
                h_flat = h_pert
            
            base_loss = 0.5*((h_flat - mu + 1e-5) / sg).pow(2)
            current_epoch = getattr(self, 'current_epoch', 0)

            # For training stability
            if current_epoch >= 100:
                enc_loss = sg.log() + base_loss
            else:
                enc_loss = base_loss

            # Decoder loss
            dec_losses = []
            for i in range(x.shape[0]):
                recon = self._decode_from_latent(h_flat[i:i+1], x_enc[i:i+1])
                dec_losses.append(self.mse(recon, target_pert[i:i+1]))
            dec_loss = torch.mean(torch.stack(dec_losses))

            return (enc_loss + dec_loss).sum()
        else:
            mu = self.encode(x)
            return self.decode(mu, x)

    # ── Convenience: compute only encoder loss (for perturbation updates) ─

    def encoder_loss(self, x, h, a=None, b=None):
        """Compute only the encoder probability (used during perturbation optimization).

        Args:
            x: Input image.
            h: Current latent vector.
            a, b: Optional perturbations.

        Returns:
            Encoder probability tensor (batch, latent_size).
        """
        x_enc = x + a if a is not None else x
        h_pert = h + b if b is not None else h
        features = self._encode(x_enc)
        mu, sg = self._bottleneck_encode(features)
        if h_pert.dim() == 3:
            h_flat = h_pert.squeeze(1)
        else:
            h_flat = h_pert
            
        base_loss = 0.5*((h_flat - mu + 1e-5) / sg).pow(2)
        current_epoch = getattr(self, 'current_epoch', 0)

        if current_epoch >= 100:
            return sg.log() + base_loss
        else:
            return base_loss

    def decoder_loss(self, x, target, h, a=None, b=None, c=None):
        """Compute only the decoder MSE loss (used during perturbation optimization).

        Args:
            x: Input image.
            target: Reference image.
            h: Current latent vector.
            a, b, c: Optional perturbations.

        Returns:
            Scalar decoder MSE loss.
        """
        x_enc = x + a if a is not None else x
        h_pert = h + b if b is not None else h
        target_pert = target + c if c is not None else target
        if h_pert.dim() == 3:
            h_flat = h_pert.squeeze(1)
        else:
            h_flat = h_pert

        dec_losses = []
        for i in range(x.shape[0]):
            recon = self._decode_from_latent(h_flat[i:i+1], x_enc[i:i+1])
            dec_losses.append(self.mse(recon, target_pert[i:i+1]))
        return torch.mean(torch.stack(dec_losses))

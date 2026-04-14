"""
sae_model.py — Sparse Autoencoder for mechanistic interpretability.

Architecture
------------
  x  →  W_enc (Linear + ReLU)  →  h  →  W_dec (Linear)  →  x_hat

  x:     (batch, d_in)    — raw MLP activations from the transformer
  h:     (batch, d_hidden) — sparse feature activations (mostly zero)
  x_hat: (batch, d_in)    — reconstruction of the original activations

Loss
----
  L = MSE(x, x_hat)  +  λ · ||h||₁

  MSE pushes the SAE to reconstruct faithfully.
  L1 pushes feature activations toward zero — sparsity.
  The trade-off between them is controlled by l1_coeff (λ).

Why unit-norm decoder columns?
--------------------------------
  Without normalisation the SAE can cheat: make h very large and W_dec
  very small, satisfying L1 without learning meaningful features.
  Keeping ||W_dec[:, f]||₂ = 1 for every feature f forces the encoder
  to learn genuinely sparse, meaningful directions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):

    def __init__(self, d_in: int, d_hidden: int, l1_coeff: float = 1e-3):
        """
        Args:
            d_in:      Dimension of input activations (= d_ff of the hooked layer).
            d_hidden:  Number of SAE features (typically 4–8× d_in).
            l1_coeff:  Weight on L1 sparsity penalty (λ).
                       Larger → fewer active features per token (sparser).
                       Smaller → more features active (denser, better reconstruction).
        """
        super().__init__()
        self.d_in      = d_in
        self.d_hidden  = d_hidden
        self.l1_coeff  = l1_coeff

        # Encoder: d_in → d_hidden, with bias
        self.W_enc = nn.Linear(d_in, d_hidden, bias=True)

        # Decoder: d_hidden → d_in, with bias
        # Columns kept at unit norm via normalize_decoder() after each step
        self.W_dec = nn.Linear(d_hidden, d_in, bias=True)

        # Initialise decoder columns to unit norm
        with torch.no_grad():
            self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=0)

    # ── Forward ───────────────────────────────────────────────────────────────

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map activations → sparse feature space. ReLU gives hard zeros."""
        return F.relu(self.W_enc(x))          # (batch, d_hidden)

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        """Reconstruct activations from sparse features."""
        return self.W_dec(h)                  # (batch, d_in)

    def forward(self, x: torch.Tensor):
        """
        Returns:
            loss:     scalar — total training loss
            mse_loss: scalar — reconstruction quality
            l1_loss:  scalar — sparsity penalty
            h:        (batch, d_hidden) — feature activations
            x_hat:    (batch, d_in)    — reconstructed activations
        """
        h     = self.encode(x)
        x_hat = self.decode(h)

        mse_loss = (x - x_hat).pow(2).mean()
        l1_loss  = h.abs().mean()
        loss     = mse_loss + self.l1_coeff * l1_loss

        return loss, mse_loss, l1_loss, h, x_hat

    # ── Utilities ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def normalize_decoder(self):
        """Re-normalise decoder columns to unit length after each optimiser step.
        Called once per training step, after optimizer.step()."""
        self.W_dec.weight.data = F.normalize(self.W_dec.weight.data, dim=0)

    def feature_norms(self) -> torch.Tensor:
        """L2 norm of each decoder feature direction. Should all be ≈ 1.0."""
        return self.W_dec.weight.data.norm(dim=0)   # (d_hidden,)

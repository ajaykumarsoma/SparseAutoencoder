"""
Sparse Autoencoder on MinimalTransformer MLP Activations
=========================================================
Pipeline:
  1. Load trained MinimalTransformer (Shakespeare, perplexity 4.25)
  2. Hook into Layer 1 FeedForward post-GELU (d_ff = 512 activations)
  3. Collect 163,840 activation vectors on MPS — ~335 MB
  4. Train a 512 → 2048 → 512 SAE with L1 sparsity on MPS
  5. Analyse: dead features, activation frequency, top characters per feature
  6. Save 4 publication-quality plots

Hardware target: Apple M4 (MPS). ~4–5 min total.
"""

import sys, os, time
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MT_DIR    = os.path.join(ROOT, "MinimalTransformer")
CKPT      = os.path.join(ROOT, "checkpoints", "best_model.pt")
DATA      = os.path.join(MT_DIR, "data", "shakespeare.txt")
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
sys.path.insert(0, MT_DIR)

from model  import TransformerLM
from config import TransformerConfig

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE            = "mps" if torch.backends.mps.is_available() else "cpu"
HOOK_LAYER        = 1          # middle of 4-layer model
N_COLLECT_BATCHES = 20         # 20 × 64 × 128 = 163,840 tokens
COLLECT_BATCH     = 64
SEQ_LEN           = 128
SAE_EXPANSION     = 4          # d_hidden = d_ff × 4 = 2048
L1_COEFF          = 1e-3       # sparsity pressure
LR                = 1e-4
SAE_BATCH         = 1024       # SAE mini-batch drawn from collected dataset
N_STEPS           = 3000
LOG_EVERY         = 300
SEED              = 42

torch.manual_seed(SEED)
print("=" * 60)
print("Sparse Autoencoder — MinimalTransformer MLP Features")
print("=" * 60)
print(f"Device : {DEVICE}")

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1 — Load MinimalTransformer
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/4] Loading MinimalTransformer checkpoint...")
cfg   = TransformerConfig()
model = TransformerLM(cfg).to(DEVICE)
ckpt  = torch.load(CKPT, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval()
print(f"  d_model={cfg.d_model}  d_ff={cfg.d_ff}  n_layers={cfg.n_layers}")
print(f"  Hook target: blocks[{HOOK_LAYER}].ffn.net[1]  (GELU, dim={cfg.d_ff})")

# Build character tokenizer directly from corpus
text  = open(DATA, encoding="utf-8").read()
chars = sorted(set(text))
stoi  = {c: i for i, c in enumerate(chars)}
itos  = {i: c for i, c in enumerate(chars)}
data_tensor = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print(f"  Corpus: {len(text):,} chars  |  vocab: {len(chars)} characters")

def get_batch():
    ix = torch.randint(len(data_tensor) - SEQ_LEN, (COLLECT_BATCH,))
    return torch.stack([data_tensor[i:i + SEQ_LEN] for i in ix]).to(DEVICE)

# ─── remainder of pipeline added in subsequent commits ───────────────────────

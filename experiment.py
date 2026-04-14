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

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2 — Collect MLP Activations via Forward Hook
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n[2/4] Collecting activations ({N_COLLECT_BATCHES} batches)...")

act_buffer  = []   # list of (batch*seq, d_ff) CPU tensors
tok_buffer  = []   # list of (batch*seq,) token ids

def _hook(module, inp, out):
    # out: (batch, seq, d_ff) — GELU output on MPS
    act_buffer.append(out.detach().reshape(-1, cfg.d_ff).cpu())

hook_handle = model.blocks[HOOK_LAYER].ffn.net[1].register_forward_hook(_hook)

t0 = time.time()
with torch.no_grad():
    for i in range(N_COLLECT_BATCHES):
        batch = get_batch()                          # (64, 128)
        tok_buffer.append(batch.reshape(-1).cpu())   # store token ids
        model(batch)                                 # triggers hook
        if (i + 1) % 5 == 0:
            print(f"  batch {i+1}/{N_COLLECT_BATCHES}")

hook_handle.remove()

all_acts   = torch.cat(act_buffer,  dim=0)   # (163840, 512)  on CPU
all_tokens = torch.cat(tok_buffer,  dim=0)   # (163840,)      on CPU
n_tokens   = all_acts.shape[0]
print(f"  Collected {n_tokens:,} activation vectors in {time.time()-t0:.1f}s")
print(f"  Tensor size: {all_acts.numel()*4/1e6:.0f} MB")

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3 — Train Sparse Autoencoder
# ─────────────────────────────────────────────────────────────────────────────
from sae_model import SparseAutoencoder

d_in     = cfg.d_ff                   # 512
d_hidden = d_in * SAE_EXPANSION       # 2048

print(f"\n[3/4] Training SAE  ({d_in} → {d_hidden} → {d_in})  on {DEVICE}...")
print(f"  L1_COEFF={L1_COEFF}  LR={LR}  steps={N_STEPS}  batch={SAE_BATCH}")

sae = SparseAutoencoder(d_in, d_hidden, L1_COEFF).to(DEVICE)
opt = torch.optim.Adam(sae.parameters(), lr=LR)

# Move collected dataset to MPS for fast mini-batch sampling
all_acts_dev = all_acts.to(DEVICE)

history = {"loss": [], "mse": [], "l1": [], "l0": []}
t1 = time.time()

for step in range(1, N_STEPS + 1):
    idx   = torch.randint(n_tokens, (SAE_BATCH,), device=DEVICE)
    x     = all_acts_dev[idx]                       # (1024, 512)

    opt.zero_grad()
    loss, mse, l1, h, _ = sae(x)
    loss.backward()
    opt.step()
    sae.normalize_decoder()                          # keep decoder unit-norm

    l0 = (h.detach() > 0).float().sum(dim=-1).mean()
    history["loss"].append(loss.item())
    history["mse"].append(mse.item())
    history["l1"].append(l1.item())
    history["l0"].append(l0.item())

    if step % LOG_EVERY == 0:
        elapsed = time.time() - t1
        print(f"  step {step:4d}/{N_STEPS} | "
              f"loss={loss.item():.4f}  mse={mse.item():.4f}  "
              f"l1={l1.item():.4f}  L0={l0.item():.1f}  [{elapsed:.0f}s]")

print(f"  Training complete in {time.time()-t1:.1f}s")

# ─────────────────────────────────────────────────────────────────────────────
# STAGE 4 — Analyse Features
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/4] Analysing features...")

sae.eval()
with torch.no_grad():
    chunk = 4096
    all_h = []
    for i in range(0, n_tokens, chunk):
        x_chunk = all_acts_dev[i:i+chunk]
        h_chunk = sae.encode(x_chunk)
        all_h.append(h_chunk.cpu())
    all_h = torch.cat(all_h, dim=0)           # (163840, 2048)  on CPU

# Activation frequency: fraction of tokens where each feature fires
freq = (all_h > 0).float().mean(dim=0)        # (2048,)
dead = (freq == 0).sum().item()
print(f"  Dead features (never fire): {dead} / {d_hidden}  ({100*dead/d_hidden:.1f}%)")
print(f"  Median activation frequency: {freq.median().item()*100:.2f}%")
print(f"  Max activation frequency:    {freq.max().item()*100:.2f}%")

# For each feature: which characters activate it most on average
feature_top_chars = []
for f in range(d_hidden):
    acts_f = all_h[:, f]
    mask   = acts_f > 0.0
    if mask.sum() == 0:
        feature_top_chars.append([]); continue
    char_sums = defaultdict(float)
    char_cnts = defaultdict(int)
    for tok_id, act_val in zip(all_tokens[mask].tolist(), acts_f[mask].tolist()):
        c = itos[tok_id]
        char_sums[c] += act_val
        char_cnts[c] += 1
    avg = {c: char_sums[c] / char_cnts[c] for c in char_sums}
    feature_top_chars.append(sorted(avg.items(), key=lambda x: -x[1])[:6])

# Top 12 most specialised features (alive + highest top-char mean)
feature_scores = [(f, tops[0][1]) for f, tops in enumerate(feature_top_chars) if tops]
feature_scores.sort(key=lambda x: -x[1])
top12_features = [fs[0] for fs in feature_scores[:12]]
print(f"  Top feature (#{top12_features[0]}): "
      f"fires on '{feature_top_chars[top12_features[0]][0][0]}'  "
      f"mean_act={feature_top_chars[top12_features[0]][0][1]:.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────

# ── Plot 1: Training loss curves ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
steps_arr = np.arange(1, N_STEPS + 1)
smooth = lambda x, w=30: np.convolve(x, np.ones(w)/w, mode="valid")

for ax, key, colour, label in [
    (axes[0], "mse",  "#2563eb", "MSE (reconstruction)"),
    (axes[1], "l1",   "#16a34a", "L1 (sparsity penalty)"),
    (axes[2], "loss", "#dc2626", "Total loss"),
]:
    raw = np.array(history[key])
    ax.plot(steps_arr, raw, alpha=0.25, color=colour)
    s = smooth(raw)
    ax.plot(steps_arr[len(steps_arr)-len(s):], s, color=colour, linewidth=2)
    ax.set_title(label, fontsize=11)
    ax.set_xlabel("Step"); ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)

fig.suptitle("SAE Training Loss — MinimalTransformer Layer 1 MLP", fontsize=12)
plt.tight_layout()
p1 = os.path.join(PLOTS_DIR, "sae_training_loss.png")
fig.savefig(p1, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p1}")

# ── Plot 2: Feature sparsity ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
freq_np = freq.numpy() * 100

axes[0].hist(freq_np, bins=60, color="#2563eb", alpha=0.8, edgecolor="white")
axes[0].axvline(0, color="red", linestyle="--", linewidth=1.5,
                label=f"Dead features: {dead} ({100*dead/d_hidden:.1f}%)")
axes[0].set_xlabel("Activation Frequency (%)"); axes[0].set_ylabel("Number of Features")
axes[0].set_title("Feature Activation Frequency Distribution")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(steps_arr, history["l0"], alpha=0.3, color="#7c3aed")
s_l0 = smooth(np.array(history["l0"]))
axes[1].plot(steps_arr[len(steps_arr)-len(s_l0):], s_l0, color="#7c3aed", linewidth=2)
axes[1].set_xlabel("Training Step"); axes[1].set_ylabel("L0 — Avg features active per token")
axes[1].set_title("Sparsity (L0) During Training\n(lower = sparser features)")
axes[1].grid(alpha=0.3)

fig.suptitle("SAE Feature Sparsity Analysis", fontsize=12)
plt.tight_layout()
p2 = os.path.join(PLOTS_DIR, "feature_sparsity.png")
fig.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p2}")

# ── Plot 3: Feature dashboard ─────────────────────────────────────────────────
fig, axes = plt.subplots(3, 4, figsize=(16, 10))
colours = plt.cm.Blues(np.linspace(0.4, 0.9, 6))

for ax, feat_idx in zip(axes.flat, top12_features):
    tops = feature_top_chars[feat_idx][:6]
    if not tops:
        ax.set_visible(False); continue
    chars_ = [repr(c)[1:-1] for c, _ in tops]
    vals_  = [v for _, v in tops]
    ax.barh(chars_[::-1], vals_[::-1], color=colours)
    ax.set_title(f"Feature #{feat_idx}\nfreq={freq[feat_idx]*100:.1f}%", fontsize=9)
    ax.set_xlabel("Mean activation", fontsize=8)
    ax.tick_params(axis="y", labelsize=9); ax.grid(axis="x", alpha=0.3)

fig.suptitle("SAE Feature Dashboard — Top 12 Most Specialised Features\n"
             "Each panel: which characters activate that feature most strongly", fontsize=12)
plt.tight_layout()
p3 = os.path.join(PLOTS_DIR, "feature_dashboard.png")
fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p3}")

# ── Plot 4: Decoder feature geometry ─────────────────────────────────────────
n_show    = 40
W_dec     = sae.W_dec.weight.data.cpu()          # (d_in, d_hidden)
top40_idx = freq.topk(n_show).indices
W_top     = F.normalize(W_dec[:, top40_idx].T, dim=1)
sim       = (W_top @ W_top.T).numpy()

fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
plt.colorbar(im, ax=ax, label="Cosine Similarity")
lbls = [f"F{top40_idx[i].item()}" for i in range(n_show)]
ax.set_xticks(range(n_show)); ax.set_xticklabels(lbls, rotation=90, fontsize=6)
ax.set_yticks(range(n_show)); ax.set_yticklabels(lbls, fontsize=6)
ax.set_title("Decoder Feature Geometry — Cosine Similarity (top 40 features)\n"
             "Off-diagonal ≈ 0 confirms features are nearly orthogonal (superposition)", fontsize=11)
plt.tight_layout()
p4 = os.path.join(PLOTS_DIR, "feature_geometry.png")
fig.savefig(p4, dpi=150, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p4}")

# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("EXPERIMENT COMPLETE")
print("=" * 60)
print(f"  SAE: {d_in} → {d_hidden} → {d_in}  |  L1={L1_COEFF}")
print(f"  Final MSE  : {history['mse'][-1]:.4f}")
print(f"  Final L0   : {history['l0'][-1]:.1f} features/token")
print(f"  Dead feats : {dead} / {d_hidden}")
print(f"\nTop 5 most specialised features:")
for rank, (fidx, score) in enumerate(feature_scores[:5], 1):
    char_str = ", ".join(f"'{c}'={v:.2f}" for c, v in feature_top_chars[fidx][:3])
    print(f"  #{rank} Feature {fidx:4d}: {char_str}")
print(f"\nPlots → {PLOTS_DIR}/")

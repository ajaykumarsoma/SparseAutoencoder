# Sparse Autoencoder on MinimalTransformer MLP Activations

Mechanistic interpretability experiment: **training a Sparse Autoencoder (SAE) to find interpretable features inside a trained character-level language model** — implementing the core technique behind Anthropic's ongoing superposition research.

> *"Polysemanticity [arises] because networks want to represent more features than they have neurons."*
> — Elhage et al., Anthropic (2022)

---

## What Is a Sparse Autoencoder (SAE)?

Neural networks are **polysemantic**: individual neurons respond to many unrelated concepts simultaneously because the model needs to compress more features than it has dimensions. This makes interpretability hard — you can't just "read off" what a neuron means.

An SAE solves this by learning a **larger, sparse dictionary of features**:

```
x  →  W_enc (Linear + ReLU)  →  h  →  W_dec (Linear)  →  x̂

x:   (batch, d_in)     — raw MLP activations from the transformer
h:   (batch, d_hidden)  — sparse features  (mostly zeros per token)
x̂:   (batch, d_in)     — faithful reconstruction of x

Loss = MSE(x, x̂)  +  λ · ‖h‖₁
         ↑                  ↑
   reconstruct well    stay sparse
```

The L1 penalty forces most of `h` to be exactly zero — each token activates only a few features. Sparse features tend to be **monosemantic**: each encodes one concept.

The decoder columns `W_dec[:, f]` are kept unit-norm throughout training, preventing the SAE from cheating by scaling activations instead of learning meaningful directions.

---

## Experiment

### Source Model
[**MinimalTransformer**](https://github.com/ajaykumarsoma/MinimalTransformer) — a 4-layer decoder-only Transformer (800K params) trained on Tiny Shakespeare, perplexity **4.25**. Character-level tokenization, 65-token vocab.

### Hook Target
Layer 1 FeedForward post-GELU activation — the `d_ff = 512` dimensional hidden state:
```
blocks[1].ffn.net[1]   →   output shape: (batch, seq, 512)
```
This is the standard SAE target: the neurons here are superposed and benefit most from dictionary learning.

### SAE Architecture
```
512  →  2048  →  512
      (4× expansion)
```
| Parameter | Value | Rationale |
|---|---|---|
| `d_in` | 512 | d_ff of hooked layer |
| `d_hidden` | 2048 | 4× expansion (standard in SAE literature) |
| `l1_coeff` | 1e-3 | Sparsity pressure |
| `lr` | 1e-4 | Adam optimiser |
| `n_steps` | 3000 | Converges in ~2 min on MPS |
| `batch_size` | 1024 | Mini-batches from collected dataset |

### Data Collection
20 random batches of (64 sequences × 128 tokens) → **163,840 activation vectors** (~336 MB) collected via `register_forward_hook` in **1.9 seconds** on Apple M4 MPS.

---

## Results

### Training Loss

![Training Loss](plots/sae_training_loss.png)

MSE drops from ~0.015 → **0.0002** over 3000 steps — the SAE reconstructs MLP activations with very high fidelity. L1 loss grows as features become more active and meaningful. Total training time: **~2 minutes on Apple M4 (MPS)**.

### Feature Sparsity

![Feature Sparsity](plots/feature_sparsity.png)

| Metric | Value |
|---|---|
| Dead features (never fire) | **0 / 2048** (0%) |
| Median activation frequency | 99.1% |
| Final L0 (features active / token) | **1681 / 2048** |

**Honest assessment — the SAE did not achieve meaningful sparsity on this run.** An L0 of 1681 out of 2048 means ~82% of features are active for every token, which is essentially dense. A well-trained SAE for MI typically targets L0 in the range of 10–100 (Cunningham et al. 2023 report L0 ≈ 25 for GPT-2 Small MLP layers).

The root cause is that `L1_COEFF=1e-3` was too weak relative to the scale of this model's activations. The MSE reached 0.0002 — excellent reconstruction — but the sparsity penalty was not strong enough to force the encoder toward hard zeros. Increasing `L1_COEFF` to `1e-2` would trade some reconstruction quality for genuine sparsity and is the clear next step.

The zero dead features are consistent with this: when L1 is too weak, no features are penalised into silence, so all 2048 features find some small signal to encode.

Despite the high L0, the most active features do show measurable character specialisation, described below.

### Feature Dashboard — Most Specialised Features

![Feature Dashboard](plots/feature_dashboard.png)

Even under dense polysemantic conditions, the SAE learns features with **measurable character specialisation**. The most selective features fire disproportionately on rare characters:

| Feature | Top Characters | Interpretation |
|---|---|---|
| #1192 | `Y`, `y`, `3` | Uppercase/rare character detector |
| #1874 | `B`, `H`, `Q` | Rare uppercase letter cluster |
| #1313 | `Q`, `3`, `N` | Uncommon character detector |
| #743  | `3`, `Q`, `?` | Digit / punctuation detector |
| #460  | `Q`, `J`, `Y` | Low-frequency character cluster |

These characters (`Q`, `Y`, `J`, `3`, `?`) are the rarest in Shakespeare, appearing in fewer than 0.1% of positions. The SAE learns to assign dedicated features to tokens that the main model must handle with precision — matching the theoretical prediction that rare, high-information tokens get the most monosemantic treatment.

### Feature Geometry

![Feature Geometry](plots/feature_geometry.png)

Cosine similarity of the top 40 decoder feature directions. Most off-diagonal entries are small, reflecting that the unit-norm constraint during training spreads features across different directions in the 512-dimensional activation space. This is expected from the geometry (2048 unit vectors in ℝ⁵¹² will be roughly orthogonal on average) and does not by itself confirm meaningful feature separation — that would require showing that the directions correspond to distinct semantic concepts, which requires the sparsity improvement described above.

---

## How to Run

```bash
git clone https://github.com/ajaykumarsoma/SparseAutoencoder.git
cd SparseAutoencoder

# Requires a trained MinimalTransformer checkpoint at ../checkpoints/best_model.pt
# See: https://github.com/ajaykumarsoma/MinimalTransformer

python -m venv venv && source venv/bin/activate
pip install torch einops matplotlib

python experiment.py
# ~2 min on Apple M4 MPS
# ~5 min on CPU
# Saves 4 plots to plots/
```

### Tuning Sparsity
```python
# In experiment.py — increase L1 for sparser (more monosemantic) features:
L1_COEFF = 1e-2   # 10× stronger → fewer features active per token
L1_COEFF = 1e-3   # default — high reconstruction quality, high L0
L1_COEFF = 1e-4   # very dense — almost no sparsity pressure
```

---

## Code Structure

```
SparseAutoencoder/
├── sae_model.py    # SparseAutoencoder class: encode, decode, forward, normalize_decoder
├── experiment.py   # Full pipeline: collect → train → analyse → plot
└── plots/          # Generated outputs (4 PNG files)
```

### `sae_model.py` — Key Design Decisions

| Decision | Reason |
|---|---|
| ReLU (not sigmoid) | Gives exact hard zeros — cleaner L0 measurement |
| Unit-norm decoder columns | Prevents scaling trick; forces meaningful feature directions |
| Bias on both encoder and decoder | Allows centering without a separate pre-processing step |
| `normalize_decoder()` after every step | Maintains geometric constraint throughout training |

---

## Connection to the Literature

| Concept | Implementation |
|---|---|
| Dictionary learning | SAE learns an overcomplete basis (2048 > 512) |
| Superposition hypothesis | Consistent with findings: dense L0 suggests the MLP is highly polysemantic; further experiments with stronger L1 needed to isolate individual features |
| Monosemanticity | Partially observed in the most selective features (rare characters); not achieved globally due to weak L1 |
| L1 sparsity | Standard penalty from compressed sensing / sparse coding |

**Primary reference**: Elhage et al. (2022) — *Toy Models of Superposition*
https://transformer-circuits.pub/2022/toy_model/index.html

**SAE methodology**: Cunningham et al. (2023) — *Sparse Autoencoders Find Highly Interpretable Features in Language Models*
https://arxiv.org/abs/2309.08600

---

## Related Projects

| Project | Description |
|---|---|
| [MinimalTransformer](https://github.com/ajaykumarsoma/MinimalTransformer) | Source model: 4-layer Transformer trained on Shakespeare (perplexity 4.25) |
| [GPT2CircuitAnalysis](https://github.com/ajaykumarsoma/GPT2CircuitAnalysis) | Induction head detection in GPT-2 Small (replicates Olsson et al. 2022) |

---

## What I'd Do Next

1. **Tune L1_COEFF upward** (`1e-2`, `5e-2`) until L0 drops to the 10–100 range — this is the most impactful single change
2. **Apply to GPT-2 MLP layers** — larger d_ff (3072), richer vocabulary, and more training data should yield cleaner monosemantic features
3. **Implement the neuron-level dashboard from Anthropic's Scaling Monosemanticity** — for each live feature, show max-activating token sequences with surrounding context (not just isolated characters)
4. **Add ghost grads** — a technique from the SAE literature that prevents dead features by injecting gradient signal into neurons that haven't activated recently

---

*Experiment verified on Apple M4 MacBook Air (MPS), April 2026. Fully reproducible with `python experiment.py`.*

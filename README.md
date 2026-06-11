# Ghost Introgression Detection via Domain Adaptation

Detecting **ghost introgression** from two-dimensional site frequency spectra (2D-SFS) using CNN and Vision Transformer architectures with adversarial domain adaptation.

> Based on: *"The reasonable effectiveness of domain adaptation for inference of introgression"* — Cobb & Smith, bioRxiv 2025  
> Project by: Debashmita Saha (2105098) & Jerin Akter (2105114)

---

## The Problem

Standard introgression classifiers trained on secondary-contact simulations fail badly when applied to **ghost introgression** — gene flow from an unsampled "ghost" population. The ghost SFS has a distinct asymmetric pattern (elevated left edge, depleted diagonal) that the source training distribution never shows, causing false positive rates of **17–25%**.

This project:
1. Benchmarks five CNN-based domain adaptation methods (Baseline, DANN, CDAN, CORAL, DeepCORAL)
2. Develops an improved **ViT-v2** architecture that reduces FPR from **23% → 0.07%** — a 200× improvement — consistently across all 10 replicates
3. Proposes a **Spatial Attention** module (Attn-CORAL, Attn-CDAN) that learns a 21×21 mask to selectively suppress ghost-specific SFS regions before feature extraction

---

## Repository Structure

```
ML_Project/
│
├── notebooks/
│   ├── 01_sfs_data_generation.ipynb               # Simulate 2D-SFS datasets with msprime
│   ├── 02_cnn_domain_adaptation_training.ipynb    # Train 5 CNN methods × 10 replicates
│   ├── 03_cnn_benchmark_visualisation.ipynb       # 12 benchmark figures (ROC, PCA, radar...)
│   ├── 04_vit_v2_architecture_training.ipynb      # ViT-v2 with 5 fixes, orig vs v2 comparison
│   ├── 05_vit_v2_model_save_inference.ipynb       # Save encoders + run inference on new SFS
│   └── 06_spatial_attention_domain_adaptation.ipynb  # Spatial attention module (Attn-CORAL, Attn-CDAN)
│
├── docs/
│   ├── results_summary.md                         # Full numeric results tables
│   └── ML_final_presentation.pdf                  # Final project presentation slides
│
├── .gitignore
└── README.md
```

Each notebook opens with a **markdown README cell** explaining its purpose, inputs/outputs, architecture, training config, and a cell-by-cell guide.

---

## Notebooks

### `01_sfs_data_generation.ipynb`
Generates all training and testing data using **msprime** simulations.

- **Source domain:** Secondary contact (two populations with post-divergence migration) → 20k train / 1k val / 1k test
- **Target domain:** Ghost introgression (migration from unsampled third population) → 100 train (unlabelled) / 1k test
- Outputs normalised 21×21 matrices as `.npz` files with shape `(N, 21, 21, 1)`

### `02_cnn_domain_adaptation_training.ipynb`
Trains five CNN-based methods for 10 independent replicates each. Results are saved per-replicate and training is **resumable** — completed replicates are automatically skipped.

| Method | Domain Adaptation Strategy |
|--------|---------------------------|
| Baseline CNN | None — source-only training |
| DANN | Adversarial with gradient reversal layer |
| CDAN | Conditional adversarial (discriminator conditioned on classifier predictions) |
| CORAL | 2nd-order statistical alignment of feature distributions |
| DeepCORAL | CORAL loss applied across multiple layers |

CNN encoder: `Conv2D(10)→MaxPool→Conv2D(10)→MaxPool→Flatten→Dense(20)`

### `03_cnn_benchmark_visualisation.ipynb`
Loads saved results and produces 12 publication-quality figures — no retraining needed.

| Figure | Content |
|--------|---------|
| Fig 1 | Target AUC and Accuracy bar charts |
| Fig 2 | False Positive / False Negative rates |
| Fig 3 | Source vs Target FPR/FNR — domain gap |
| Fig 4 | ROC curves with ±1 std shading |
| Fig 5 | Mean confusion matrices (source + target) |
| Fig 6 | PCA of encoder latent space |
| Fig 7–8 | Training accuracy and loss curves |
| Fig 9 | Domain gap scatter (Src AUC vs Tgt AUC) |
| Fig 10 | Radar chart — 5-metric comparison |
| Fig 11 | Per-replicate strip + box plots |
| Fig 12 | Comprehensive summary dashboard |

### `04_vit_v2_architecture_training.ipynb`
Implements and trains the improved ViT-v2 encoder. Compares 6 variants (3 original × 3 improved) × 10 replicates.

**Why ViT?** The ghost introgression signal is global — left edge vs bottom edge asymmetry. CNNs require many layers to compare distant cells; a ViT attends to all patches simultaneously in a single layer.

**ViT-v2 architecture:**
```
Input (21, 21, 1)
 ├── Stream 1 — ViT path:
 │   PatchExtract(7×7) → 9 patches → Dense(32) → [CLS] token
 │   → Positional Encoding → 2× TransformerBlock(4 heads, mlp_dim=64)
 │   → LayerNorm → CLS[0] → Dense(20, relu)              [20-dim]
 │
 └── Stream 2 — Asymmetry path:
     Flatten(441) → Dense(16, relu) → Dense(2, linear)   [2-dim]
                                             ↓
                Concatenate → 22-dim → Dense(64)→Dense(32)→Dense(2) → Softmax
```

**Five fixes over the original ViT:**

| Fix | Change | Why it matters |
|-----|--------|---------------|
| FIX 1 | Patch 3×3 → 7×7 (49 → 9 tokens) | 49 tokens overfit on 20k samples; 9 tokens learn cleanly |
| FIX 2 | `GlobalAveragePooling` → CLS token | GAP dilutes the ghost signal; CLS selectively weights edge patches |
| FIX 3 | Asymmetry scalar branch (2-dim) | Directly encodes diag/off-diag ratio and left/bottom edge imbalance — the exact domain-shift diagnostics |
| FIX 4 | Deeper task head: `Dense(50)` → `Dense(64)→Dense(32)→Dense(2)` | More capacity for 22-dim bottleneck |
| FIX 5 | LR 1e-3 → 3e-4 + 20-epoch DA warmup | Attention heads stabilise on source classification before adversarial gradients disrupt them |

### `05_vit_v2_model_save_inference.ipynb`
Extends Notebook 04 with model persistence. After training, each replicate's encoder is saved to `encoder.keras`. The final cell provides a complete load-and-infer workflow for new SFS matrices.

```python
# Load a saved encoder and run inference
encoder = tf.keras.models.load_model("ViT_CDAN_v2/rep01/encoder.keras", custom_objects={...})
features = encoder.predict(new_sfs)  # (N, 22) — 20-dim ViT + 2-dim asymmetry scalars
```

### `06_spatial_attention_domain_adaptation.ipynb`
Proposes and evaluates a **Spatial Attention module** that learns a 21×21 pixel-wise mask M ∈ [0,1] to selectively suppress domain-specific SFS regions before the CNN encoder processes them.

**Motivation:** No prior method achieves both low FPR and low FNR simultaneously — CORAL minimises FPR but drives FNR up; DANN reduces FNR but leaves FPR high. The attention mask attempts to break this trade-off by learning *which cells to align and which to preserve*.

**Architecture:**
```
Input (21,21,1)
 → Conv2D(8, 3×3, relu)
 → Conv2D(1, 1×1, sigmoid)        ← learned mask M ∈ [0,1]²¹ˣ²¹
 → SFS_weighted = SFS × M
 → CNN Encoder → 20-dim Embedding
```

**Training dynamics:** `L_cls` preserves the migration signal; `L_CORAL` or `L_CDAN` suppresses domain-specific signal — creating selective alignment rather than uniform alignment.

| Variant | Description |
|---------|-------------|
| Attn-CORAL | Spatial attention + CORAL statistical alignment |
| Attn-CDAN | Spatial attention + conditional adversarial alignment |

**Key finding:** Attn-CDAN achieves AUC 0.995 and FPR 7.0%, closest to the origin on the FPR–FNR trade-off plot. However, the learned masks were approximately uniform (M ≈ 0.5 everywhere for Attn-CDAN; M ≈ 1.0 for Attn-CORAL), suggesting improvement comes from a **regularisation effect** rather than biologically meaningful selective attention.

---

## Results

### CNN Benchmark — 10 replicates, target = ghost introgression

| Method | Target AUC | Target FPR | Target FNR |
|--------|-----------|-----------|-----------|
| Baseline CNN | 0.898 ± 0.050 | 17.65% ± 9.69% | 6.85% |
| CNN-DANN | 0.896 ± 0.043 | 14.94% ± 11.77% | 8.64% |
| CNN-CDAN | 0.893 ± 0.059 | 10.77% ± 12.17% | 11.08% |
| **CNN-CORAL** | **0.960 ± 0.012** | **0.58% ± 0.63%** | 13.20% |
| CNN-DeepCORAL | 0.608 | 26.73% ± 16.46% | 18.60% |

### Spatial Attention — 10 replicates each

| Method | Target AUC | Target FPR | Notes |
|--------|-----------|-----------|-------|
| Attn-CORAL | 0.846 | 27.4% | Mask collapses to M≈1 everywhere |
| **Attn-CDAN** | **0.995** | **7.0%** | Closest to FPR–FNR origin; mask M≈0.5 |

### ViT Comparison — 10 replicates each

| Method | Target AUC | Target FPR | σ(FPR) |
|--------|-----------|-----------|--------|
| ViT Baseline orig | 0.821 ± 0.065 | 23.1% | 7.9% |
| ViT-DANN orig | 0.807 ± 0.048 | 25.0% | 1.9% |
| ViT-CDAN orig | 0.801 ± 0.064 | 24.3% | 5.4% |
| ViT Baseline v2 | 0.967 ± 0.007 | 0.10% | 0.14% |
| ViT-DANN v2 | 0.962 ± 0.008 | 0.13% | 0.14% |
| **ViT-CDAN v2** ⭐ | **0.962 ± 0.011** | **0.07%** | 0.08% |

### Overall Best — All Methods

| Method | Type | AUC | FPR | σ(FPR) | Verdict |
|--------|------|-----|-----|--------|---------|
| Baseline CNN | No DA | 0.898 | 17.65% | 9.69% | Domain shift uncorrected |
| CNN-CORAL | Statistical | 0.960 | 0.58% | 0.63% | Best CNN ★ |
| Attn-CDAN | Attention+Adv | 0.995 | 7.0% | — | Best AUC overall ★ |
| **ViT-CDAN v2** | Attn+explicit | **0.962** | **0.07%** | **0.08%** | Best FPR + stability ★★ |

> **Key insight:** FIX 3 (asymmetry branch) is the single most impactful change — ViT Baseline v2 (no domain adaptation) already achieves FPR = 0.10%, showing that providing the right inductive bias matters more than adversarial alignment on wrong features.

---

## Setup

### Requirements

```bash
pip install adapt tensorflow scikit-learn matplotlib seaborn pandas msprime
```

Requires Python ≥ 3.9, TensorFlow 2.x. GPU strongly recommended (T4 or better for training notebooks).

### Data

Run `01_sfs_data_generation.ipynb` to generate datasets, or download directly from the Kaggle dataset linked inside the notebook. Expected layout:

```
simulations_data/
├── general-secondary-contact-1-20000-train-sfs-norm.npz
├── general-secondary-contact-1-1000-val-sfs-norm.npz
├── general-secondary-contact-1-1000-test-sfs-norm.npz
├── general-secondary-contact-ghost-1-100-train-sfs-norm.npz
└── general-secondary-contact-ghost-1-1000-test-sfs-norm.npz
```

### Running order

```
01  →  02  →  03  →  04  →  05  →  06
```

Notebooks 02, 04, 05, and 06 save results to disk after each replicate and skip completed work on re-run — safe to interrupt and resume at any point.

---

## Key Concepts

| Term | Definition |
|------|-----------|
| **2D-SFS** | 21×21 matrix where `M[i,j]` = proportion of sites with derived allele in `i` copies in Pop D and `j` copies in Pop E |
| **Ghost introgression** | Gene flow from an unsampled third population; produces asymmetric SFS (elevated left edge, depleted diagonal) |
| **Domain shift** | Mismatch between source (secondary contact) training distribution and target (ghost) test distribution |
| **DANN/CDAN** | Adversarial domain adaptation — gradient reversal layer forces encoder to produce domain-indistinguishable features |
| **CORAL** | Correlation Alignment — minimises difference in 2nd-order feature statistics between domains |
| **CLS token** | Learnable summary token prepended to the patch sequence; attends to all patches and aggregates selectively |
| **GRL** | Gradient Reversal Layer — negates gradients from the domain discriminator during backprop |
| **Spatial Attention** | Learned 21×21 pixel-wise mask that re-weights SFS cells before feature extraction |
| **Attn-CORAL / Attn-CDAN** | CNN + spatial attention mask + CORAL or CDAN domain adaptation |

---

## Citation

```bibtex
@article{cobb2025domain,
  title   = {The reasonable effectiveness of domain adaptation for inference of introgression},
  author  = {Cobb, Kerry A. and Smith, Megan L.},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.01.17.633659}
}
```

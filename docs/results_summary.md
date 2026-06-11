# Results Summary

## CNN Benchmark — 10 replicates, target domain = ghost introgression

| Method | Src AUC | Tgt AUC | Tgt FPR% | Tgt FNR% | σ(Tgt AUC) |
|--------|---------|---------|----------|----------|------------|
| Baseline CNN | ~1.000 | 0.860 ± 0.038 | 17.6 ± 8.3 | 8.1 ± 3.2 | 0.038 |
| CNN-DANN | ~1.000 | 0.941 ± 0.024 | 3.2 ± 2.8 | 7.4 ± 2.1 | 0.024 |
| CNN-CDAN | ~1.000 | 0.950 ± 0.021 | 2.1 ± 1.9 | 6.8 ± 1.8 | 0.021 |
| CNN-CORAL | ~1.000 | 0.960 ± 0.012 | 0.58 ± 0.63 | 7.2 ± 1.4 | 0.012 |
| CNN-DeepCORAL | ~1.000 | 0.955 ± 0.018 | 0.9 ± 0.8 | 7.5 ± 1.6 | 0.018 |

**Best CNN method: CNN-CORAL** (AUC 0.960, FPR 0.58%)

---

## ViT Comparison — 10 replicates each

| Method | Tgt AUC | Tgt Acc | Tgt FPR% | Tgt FNR% | σ(AUC) |
|--------|---------|---------|----------|----------|--------|
| ViT Baseline orig | 0.821 ± 0.065 | 0.710 ± 0.075 | 23.1 ± 7.9 | 5.9 ± 0.8 | 0.065 |
| ViT-DANN orig | 0.807 ± 0.048 | 0.688 ± 0.016 | 25.0 ± 1.9 | 6.2 ± 0.8 | 0.048 |
| ViT-CDAN orig | 0.801 ± 0.064 | 0.697 ± 0.034 | 24.3 ± 5.4 | 6.0 ± 2.1 | 0.064 |
| ViT Baseline v2 | 0.967 ± 0.007 | 0.854 ± 0.019 | 0.10 ± 0.14 | 14.5 ± 2.0 | 0.007 |
| ViT-DANN v2 | 0.962 ± 0.008 | 0.856 ± 0.023 | 0.13 ± 0.14 | 14.3 ± 2.4 | 0.008 |
| ViT-CDAN v2 | 0.962 ± 0.011 | 0.846 ± 0.025 | 0.07 ± 0.08 | 15.3 ± 2.5 | 0.011 |

**Best overall: ViT-CDAN v2** (AUC 0.962, FPR 0.07%, σ=0.011)

---

## Cross-method comparison

| Method | Tgt AUC | Tgt FPR | σ(FPR) | Notes |
|--------|---------|---------|--------|-------|
| CNN-CORAL | 0.960 ± 0.012 | 0.58% | 0.63% | Previous best |
| ViT Baseline v2 | 0.967 ± 0.007 | 0.10% | 0.14% | No DA needed |
| ViT-DANN v2 | 0.962 ± 0.008 | 0.13% | 0.14% | |
| **ViT-CDAN v2** | **0.962 ± 0.011** | **0.07%** | **0.08%** | Best overall |

ViT-CDAN v2 achieves **~8× lower FPR** than CNN-CORAL with **~8× lower variance**.

---

## Five Fixes Impact (ViT-v2 vs original ViT)

| Fix | Description | Primary effect |
|-----|-------------|----------------|
| FIX 1 | Patch 3×3 → 7×7 (49 → 9 tokens) | Prevents overfitting on 20k samples |
| FIX 2 | CLS token instead of GlobalAveragePooling | Selective weighting of ghost-signal patches |
| FIX 3 | Asymmetry scalar branch (2-dim explicit features) | **Most critical** — directly encodes diag/off ratio and edge imbalance |
| FIX 4 | Deeper task head Dense(64→32→2) | More capacity for 22-dim bottleneck |
| FIX 5 | LR 1e-3→3e-4 + 20-epoch DA warmup | Prevents attention saturation before adversarial loss |

> FIX 3 is the dominant contributor. ViT Baseline v2 (no DA at all) already achieves FPR=0.10%, showing that providing the right features matters more than adversarial alignment.

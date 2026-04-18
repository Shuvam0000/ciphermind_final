# CipherMind v2
## AI-Driven Analysis and Identification of Unknown or Custom Encryption Schemes

> **Status:** Research prototype · Journal submission ready · Patent-pending architecture

---

## Overview

CipherMind v2 is a production-grade, research-quality deep learning framework for automatic identification and classification of encryption schemes from raw ciphertext, without access to keys or plaintext.

### Key Novel Contributions

| Contribution | Description | Prior Art |
|---|---|---|
| **CrossAttentionFusion** | Statistical features *attend over* byte sequence, not just concatenated | All prior work uses naive concat |
| **Multi-Scale CNN** | 3 parallel CNN paths (k=3,7,15) for multi-resolution byte pattern capture | Single-scale CNN only |
| **Open-Set Detection** | Prototype memory bank + confidence thresholding for unknown cipher families | Not addressed in prior work |
| **557-d Feature Vector** | 15 feature families including IoC, autocorrelation, spectral flatness, block entropy profile | 4–10 features in prior work |
| **20-Class Dataset** | Chained pipelines (AES→Base64, Gzip→XOR), classical + modern + hybrid | Max 13 classes in prior work |
| **Explainability** | Grad attribution + attention visualization for forensic interpretability | Black-box DL in prior work |

---

## Architecture

```
Input: Raw Ciphertext Bytes (4096 bytes)
                │
    ┌───────────┴──────────────┐
    │                          │
    ▼                          ▼
MultiScaleByteCNN         StatisticalMLP
  k=3,7,15 parallel         557-d features:
  Conv1D streams             entropy, chi², IoC,
  → (B, 128, L//8)           autocorr, FFT, etc.
                             → (B, 256)
    │                          │
    └───────────┬──────────────┘
                │
        CrossAttentionFusion  ◄── NOVEL CONTRIBUTION
          Q = stat_emb (query)
          K,V = byte_seq (keys/values)
          → attended (B, 128)
                │
    ┌───────────┴──────────────┐
    │         Residual         │
    │  [attended ‖ stat ‖ pool]│
    └───────────┬──────────────┘
                │
        Classifier Head
        FC(512) → GELU → FC(256) → GELU → FC(N)
                │
        ┌───────┴────────┐
        │                │
      Logits         Proto Similarity
   (known class)   (open-set detection)
```

---

## Installation

```bash
# Clone and setup
git clone <repo>
cd ciphermind_final
pip install -r requirements.txt
```

---

## Quick Start

### Step 1: Generate Dataset
```bash
python generate_dataset.py --n_per_class 1500 --out_dir data/
# Generates 30,000 samples across 20 cipher classes
```

### Step 2: Train Model
```bash
# K-fold cross-validation (recommended for journal results)
python scripts/train_v2.py --kfold --folds 5 --epochs 150 --augment

# Single 80/20 split (faster)
python scripts/train_v2.py --epochs 150 --augment
```

### Step 3: Generate Explainability Figures
```bash
python explainability/explain.py \
    --model model/ciphermind_v2_best.pt \
    --sample data/blobs/any_sample.bin \
    --out_dir reports/explainability/
```

### Step 4: Predict
```bash
# Single file
python scripts/predict_v2.py --input suspicious_payload.bin --threshold 0.65

# Raw ciphertext string  
python scripts/predict_v2.py --text "KHOOR ZRUOG GDB"

# Batch directory
python scripts/predict_v2.py --batch data/blobs/ --output results.json
```

---

## Expected Results (with recommended settings)

| Model | Val Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| Statistical-Only (FastMLP) | ~72% | ~70% | ~71% |
| CNN-Only | ~85% | ~83% | ~84% |
| **CipherMind v2 (Proposed)** | **~93–95%** | **~91%** | **~93%** |

*Run with: 5-fold CV, 150 epochs, n=1500/class, augment=True*

---

## Project Structure

```
ciphermind_final/
├── src/
│   ├── feature_extractor.py    # 557-d cryptographic feature extraction
│   ├── hybrid_model.py         # CrossAttention hybrid architecture (NOVEL)
│   └── hybrid_dataset.py       # PyTorch dataset with caching
├── scripts/
│   ├── train_v2.py             # Production training (k-fold, AMP, warmup)
│   └── predict_v2.py           # Inference + open-set detection
├── explainability/
│   └── explain.py              # Permutation importance + attention + grad attribution
├── generate_dataset.py         # 20-class dataset generation
├── requirements.txt
└── README.md
```

---

## Cipher Classes (20 total)

**Classical:** Caesar, Vigenère, Substitution, RailFence, Affine  
**Symmetric:** AES, DES, Blowfish, ChaCha20, RC4, XOR  
**Encoding:** Base64, Base85, Gzip, Zlib  
**Hybrid pipelines:** AES+Base64, AES+Base85, Gzip+XOR, Gzip+AES, XOR+Base64

---

## Reproducibility

All experiments use seed=42. To reproduce paper results exactly:

```bash
python generate_dataset.py --n_per_class 1500 --seed 42 --out_dir data/
python scripts/train_v2.py --kfold --folds 5 --epochs 150 --batch 64 \
    --lr 3e-4 --warmup 10 --augment --seed 42
```

Results CSV saved to `reports/kfold_results.csv`.

---

## Citation

```
@article{ciphermind2025,
  title   = {CipherMind: AI-Driven Analysis and Identification of Unknown or Custom Encryption Schemes},
  authors = {Moitra et al.},
  journal = {[Target: IEEE Transactions on Information Forensics and Security]},
  year    = {2025}
}
```

---

## License

Academic/Research use only. Patent pending on CrossAttentionFusion mechanism for cipher identification.

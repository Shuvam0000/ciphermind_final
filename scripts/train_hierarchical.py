"""
CipherMind v2 — Hierarchical Classifier
=========================================
Research basis:
  - Wu et al. (2015): hierarchical k-means achieves ~90% on block ciphers
  - Rocha et al. (2023): NIST STS + ML = 84% on CBC-mode block ciphers  
  - Xia et al. (2022): Feistel vs SPN structure distinguishable by ML
  - Mishra & Bhattacharjya (2013): block/stream separation dramatically
    improves overall accuracy

Architecture: 3-stage hierarchy
  Stage 1 — Family classifier (5 families, EASY, expected ~98%+)
    - CLASSICAL:    Caesar, Vigenere, Substitution, RailFence, Affine
    - COMPRESSION:  Gzip, Zlib, Base64, Base85
    - BLOCK_CIPHER: AES, DES, Blowfish
    - STREAM_CIPHER: RC4, ChaCha20, XOR
    - HYBRID:       AES_Base64, AES_Base85, Gzip_AES, Gzip_XOR, XOR_Base64

  Stage 2 — Cipher classifier within each family (HARD only where needed)
    Each sub-classifier is a smaller, specialized model trained ONLY on
    samples from that family → much higher separability within group.

Key insight from literature: AES vs DES vs Blowfish ARE separable by block
size signatures (8 vs 16 bytes). RC4 vs ChaCha20 ARE separable by first-byte
bias (RC4 has known keystream bias in bytes 0-255; ChaCha20 has 12-byte nonce
prepended). The flat 20-way classifier couldn't learn these because easy
classes dominated gradient updates.

Usage:
    python scripts/train_hierarchical.py --epochs 80 --folds 5
"""

import os, sys, json, math, random, time, argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feature_extractor import extract_features_from_bytes, FEATURE_DIM

# ─────────────────────────────────────────────────────────────────────────────
# Cipher family definitions  
# ─────────────────────────────────────────────────────────────────────────────

FAMILY_MAP = {
    # Easy to separate: low entropy, letter-frequency patterns
    "CLASSICAL":     ["Caesar", "Vigenere", "Substitution", "RailFence", "Affine"],
    # Easy: magic bytes, compression artifacts
    "COMPRESSION":   ["Gzip", "Zlib", "Base64", "Base85"],
    # Hard: all high entropy block ciphers — separated by block size signature
    "BLOCK_CIPHER":  ["AES", "DES", "Blowfish"],
    # Hard: all high entropy stream ciphers — separated by nonce/bias structure
    "STREAM_CIPHER": ["RC4", "ChaCha20", "XOR"],
    # Medium: hybrid pipelines — compression header + cipher signature
    "HYBRID":        ["AES_Base64", "AES_Base85", "Gzip_AES", "Gzip_XOR", "XOR_Base64"],
}

FAMILY_NAMES   = list(FAMILY_MAP.keys())
CIPHER_TO_FAM  = {c: f for f, ciphers in FAMILY_MAP.items() for c in ciphers}
NUM_FAMILIES   = len(FAMILY_NAMES)

# ─────────────────────────────────────────────────────────────────────────────
# Lightweight sub-classifier model
# ─────────────────────────────────────────────────────────────────────────────

# Crypto-grade feature slice indices (last 32 features = 587:619)
CRYPTO_FEAT_START = 587
CRYPTO_FEAT_END   = 619   # 32 crypto-grade features

# Which features to emphasize per family (indices into 619-d vector)
FAMILY_FEAT_FOCUS = {
    "BLOCK_CIPHER":  list(range(557, 619)),   # all structural + crypto features
    "STREAM_CIPHER": list(range(557, 619)),   # crypto features critical here  
    "HYBRID":        list(range(0, 619)),     # full vector for complex hybrids
    "CLASSICAL":     list(range(0, 297)),     # scalar + histogram features
    "COMPRESSION":   list(range(557, 592)),   # structural features
}


class FamilySubModel(nn.Module):
    """
    Expert sub-classifier for within-family cipher identification.
    
    For HARD families (BLOCK_CIPHER, STREAM_CIPHER):
      Uses DUAL-PATH architecture:
      Path 1: crypto-grade features slice (last 32-d) — high weight
      Path 2: full feature vector — global context
      Both paths merged before final classifier.
    
    For EASY families (CLASSICAL, COMPRESSION):
      Standard single-path MLP.
    """
    def __init__(self, feat_dim: int, num_classes: int,
                 family: str = "GENERIC", hidden: int = 256):
        super().__init__()
        self.family = family
        self.feat_dim = feat_dim
        self.is_hard = family in ("BLOCK_CIPHER", "STREAM_CIPHER", "HYBRID")

        if self.is_hard:
            crypto_dim = CRYPTO_FEAT_END - CRYPTO_FEAT_START
            # Crypto expert path
            self.crypto_expert = nn.Sequential(
                nn.Linear(crypto_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
            )
            # Full feature path
            self.full_path = nn.Sequential(
                nn.Linear(feat_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
            )
            merge_dim = hidden   # hidden//2 + hidden//2
            self.head = nn.Linear(merge_dim, num_classes)
            self.shortcut = nn.Linear(feat_dim, num_classes)
        else:
            self.net = nn.Sequential(
                nn.Linear(feat_dim, hidden * 2),
                nn.LayerNorm(hidden * 2),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden * 2, hidden),
                nn.GELU(),
                nn.Linear(hidden, num_classes),
            )
            self.shortcut = nn.Linear(feat_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.is_hard:
            crypto_slice = x[:, CRYPTO_FEAT_START:CRYPTO_FEAT_END]
            h_crypto = self.crypto_expert(crypto_slice)
            h_full   = self.full_path(x)
            merged   = torch.cat([h_crypto, h_full], dim=1)
            logits   = self.head(merged) + self.shortcut(x)
        else:
            logits = self.net(x) + self.shortcut(x)
        return {"logits": logits, "probs": F.softmax(logits, dim=-1)}


class FamilyClassifier(nn.Module):
    """
    Stage 1: 5-way family classifier.
    Larger capacity since 5-family separation is the critical first gate.
    """
    def __init__(self, feat_dim: int, num_families: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, num_families),
        )
        self.shortcut = nn.Linear(feat_dim, num_families)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.net(x) + self.shortcut(x)
        return {"logits": logits, "probs": F.softmax(logits, dim=-1)}


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class CipherFeatDataset(Dataset):
    """Feature-only dataset (no raw bytes needed for hierarchical classifier)."""
    def __init__(self, feats: np.ndarray, labels: np.ndarray):
        self.feats  = torch.from_numpy(feats.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.int64))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.feats[idx], self.labels[idx]


# ─────────────────────────────────────────────────────────────────────────────
# Training utilities
# ─────────────────────────────────────────────────────────────────────────────

def get_device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class WarmupCosine(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, opt, warmup, total, min_lr=1e-6):
        self.warmup = warmup; self.total = total; self.min_lr = min_lr
        super().__init__(opt)

    def get_lr(self):
        e = self.last_epoch
        if e < self.warmup:
            f = (e + 1) / max(self.warmup, 1)
        else:
            progress = (e - self.warmup) / max(1, self.total - self.warmup)
            f = max(self.min_lr / (self.base_lrs[0] + 1e-9),
                    0.5 * (1 + math.cos(math.pi * progress)))
        return [lr * f for lr in self.base_lrs]


def train_one_model(
    model: nn.Module,
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    val_feats: np.ndarray,
    val_labels: np.ndarray,
    device,
    epochs: int = 80,
    lr: float = 3e-4,
    batch: int = 128,
    patience: int = 20,
    label_name: str = "",
    use_focal: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Train a single classifier, return (best_val_acc, y_true, y_pred)."""

    train_ds = CipherFeatDataset(train_feats, train_labels)
    val_ds   = CipherFeatDataset(val_feats,   val_labels)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch * 2, shuffle=False)

    model = model.to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = WarmupCosine(opt, warmup=5, total=epochs)

    # Class weights for imbalanced within-family sets
    counts   = np.bincount(train_labels, minlength=model.net[-1].out_features
                           if hasattr(model.net[-1], 'out_features')
                           else train_labels.max() + 1)
    weights  = (1.0 / (counts + 1e-6)).astype(np.float32)
    weights /= weights.sum()
    weights  = torch.from_numpy(weights * len(counts)).to(device)

    if use_focal:
        def loss_fn(logits, targets):
            ce = F.cross_entropy(logits, targets, weight=weights,
                                  label_smoothing=0.05, reduction="none")
            pt = torch.exp(-ce)
            return ((1 - pt) ** 3.0 * ce).mean()
    else:
        ce_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
        loss_fn = lambda l, t: ce_fn(l, t)

    best_acc, patience_cnt = 0.0, 0
    best_yt, best_yp = np.array([]), np.array([])
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        for xf, yb in train_dl:
            xf, yb = xf.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            out  = model(xf)
            loss = loss_fn(out["logits"], yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        yt, yp = [], []
        with torch.no_grad():
            for xf, yb in val_dl:
                out  = model(xf.to(device))
                preds = out["probs"].argmax(1).cpu().numpy()
                yt.extend(yb.numpy()); yp.extend(preds)
        yt, yp = np.array(yt), np.array(yp)
        acc = accuracy_score(yt, yp)

        if acc > best_acc:
            best_acc, best_yt, best_yp = acc, yt, yp
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    return best_acc, best_yt, best_yp


# ─────────────────────────────────────────────────────────────────────────────
# Full hierarchical pipeline
# ─────────────────────────────────────────────────────────────────────────────

class HierarchicalCipherClassifier:
    """
    Two-stage hierarchical cipher classifier.

    Stage 1: Classify into one of 5 cipher families.
    Stage 2: For each family, classify into specific cipher.

    Prediction: p(cipher) = p(family) × p(cipher | family)
    → Propagates uncertainty from Stage 1 into final predictions.
    """
    def __init__(self, feat_dim: int, device, class_names: List[str]):
        self.feat_dim    = feat_dim
        self.device      = device
        self.class_names = class_names

        # Stage 1
        self.family_clf = FamilyClassifier(feat_dim, NUM_FAMILIES).to(device)

        # Stage 2: one sub-model per family
        self.sub_models: Dict[str, FamilySubModel] = {}
        self.sub_labels: Dict[str, List[str]] = {}
        for fam, members in FAMILY_MAP.items():
            # Only include members that exist in class_names
            members_in_data = [m for m in members if m in class_names]
            if len(members_in_data) > 1:
                self.sub_models[fam] = FamilySubModel(
                    feat_dim, len(members_in_data), family=fam
                ).to(device)
                self.sub_labels[fam] = members_in_data

    def train_stage1(self, train_feats, train_fam_labels,
                     val_feats, val_fam_labels, **kwargs):
        return train_one_model(
            self.family_clf, train_feats, train_fam_labels,
            val_feats, val_fam_labels, self.device, label_name="Stage1", **kwargs
        )

    def train_stage2(self, all_train_feats, all_train_cipher_labels,
                     all_val_feats, all_val_cipher_labels,
                     cipher_names: List[str], **kwargs):
        """Train one sub-model per family."""
        results = {}
        for fam, members in self.sub_labels.items():
            # Get indices belonging to this family
            tr_mask = np.array([cipher_names[l] in members
                                 for l in all_train_cipher_labels])
            va_mask = np.array([cipher_names[l] in members
                                 for l in all_val_cipher_labels])
            if tr_mask.sum() == 0 or va_mask.sum() == 0:
                continue

            tr_feats = all_train_feats[tr_mask]
            va_feats = all_val_feats[va_mask]

            # Relabel within family
            fam_le = {c: i for i, c in enumerate(members)}
            tr_labs = np.array([fam_le[cipher_names[l]]
                                  for l in all_train_cipher_labels[tr_mask]])
            va_labs = np.array([fam_le[cipher_names[l]]
                                  for l in all_val_cipher_labels[va_mask]])

            print(f"  Stage 2 [{fam}] — {len(members)} classes, "
                  f"{tr_mask.sum()} train, {va_mask.sum()} val")
            acc, yt, yp = train_one_model(
                self.sub_models[fam], tr_feats, tr_labs,
                va_feats, va_labs, self.device,
                label_name=fam, **kwargs
            )
            results[fam] = (acc, yt, yp)
            print(f"    → best val acc = {acc:.4f}")
        return results

    @torch.no_grad()
    def predict_proba(self, feats: torch.Tensor) -> np.ndarray:
        """
        Full hierarchical prediction.
        Returns (N, num_total_ciphers) probability matrix.
        p(cipher_c) = p(family_f) × p(cipher_c | family_f)
        """
        feats = feats.to(self.device)
        self.family_clf.eval()

        fam_probs = self.family_clf(feats)["probs"].cpu().numpy()  # (N, 5)

        total_ciphers = len(self.class_names)
        all_probs = np.zeros((feats.shape[0], total_ciphers), dtype=np.float32)

        for fi, fam in enumerate(FAMILY_NAMES):
            if fam not in self.sub_models:
                # Single-member family — all probability goes to that cipher
                members = [m for m in FAMILY_MAP[fam] if m in self.class_names]
                if members:
                    ci = self.class_names.index(members[0])
                    all_probs[:, ci] += fam_probs[:, fi]
                continue

            sub_model = self.sub_models[fam]
            sub_model.eval()
            sub_probs = sub_model(feats)["probs"].cpu().numpy()  # (N, K)

            members = self.sub_labels[fam]
            for ki, cipher in enumerate(members):
                if cipher in self.class_names:
                    ci = self.class_names.index(cipher)
                    all_probs[:, ci] += fam_probs[:, fi] * sub_probs[:, ki]

        # Normalize (small numerical errors)
        row_sums = all_probs.sum(axis=1, keepdims=True) + 1e-9
        return all_probs / row_sums

    def save(self, save_dir: Path):
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.family_clf.state_dict(),
                   save_dir / "stage1_family_clf.pt")
        for fam, model in self.sub_models.items():
            torch.save(model.state_dict(),
                       save_dir / f"stage2_{fam}.pt")
        with open(save_dir / "sub_labels.json", "w") as f:
            json.dump(self.sub_labels, f)
        print(f"Models saved to {save_dir}")

    def load(self, save_dir: Path):
        self.family_clf.load_state_dict(
            torch.load(save_dir / "stage1_family_clf.pt",
                       map_location=self.device))
        with open(save_dir / "sub_labels.json") as f:
            self.sub_labels = json.load(f)
        for fam, members in self.sub_labels.items():
            if fam not in self.sub_models:
                self.sub_models[fam] = FamilySubModel(
                    self.feat_dim, len(members)).to(self.device)
            self.sub_models[fam].load_state_dict(
                torch.load(save_dir / f"stage2_{fam}.pt",
                           map_location=self.device))


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def save_confusion_matrix(y_true, y_pred, classes, path, title=""):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    cm_n = cm.astype(float) / (cm.sum(1, keepdims=True) + 1e-9)
    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    for ax, data, fmt, t in zip(axes, [cm, cm_n], ["d", ".2f"], ["Counts", "Normalized"]):
        sns.heatmap(data, annot=True, fmt=fmt, cmap="viridis",
                    xticklabels=classes, yticklabels=classes, ax=ax, linewidths=0.3)
        ax.set_xlabel("Predicted", fontsize=11); ax.set_ylabel("True", fontsize=11)
        ax.set_title(f"{title} — {t}", fontsize=12)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300); plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser("CipherMind v2 Hierarchical Training")
    p.add_argument("--data_csv",  default="data/metadata.csv")
    p.add_argument("--blob_dir",  default="data/blobs")
    p.add_argument("--save_dir",  default="model/hierarchical")
    p.add_argument("--raw_len",   type=int,   default=4096)
    p.add_argument("--epochs",    type=int,   default=80)
    p.add_argument("--batch",     type=int,   default=128)
    p.add_argument("--lr",        type=float, default=3e-4)
    p.add_argument("--folds",     type=int,   default=5)
    p.add_argument("--patience",  type=int,   default=20)
    p.add_argument("--seed",      type=int,   default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    ROOT       = Path(__file__).resolve().parents[1]
    DATA_CSV   = ROOT / args.data_csv
    BLOB_DIR   = ROOT / args.blob_dir
    SAVE_DIR   = ROOT / args.save_dir
    REPORT_DIR = ROOT / "reports" / "hierarchical"
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load metadata ──────────────────────────────────────────────────────
    df = pd.read_csv(DATA_CSV)
    print(f"Dataset: {len(df)} samples, {df['algo'].nunique()} classes")

    le = LabelEncoder()
    cipher_labels = le.fit_transform(df["algo"].values)
    cipher_names  = list(le.classes_)
    num_ciphers   = len(cipher_names)
    print(f"Cipher classes: {cipher_names}")

    # Family labels
    family_le     = LabelEncoder()
    family_strs   = [CIPHER_TO_FAM.get(c, "UNKNOWN") for c in df["algo"].values]
    family_labels = family_le.fit_transform(family_strs)
    family_names_enc = list(family_le.classes_)
    print(f"Family classes: {family_names_enc}")

    ids = df["id"].astype(str).values

    # ── Pre-extract / load feature cache ──────────────────────────────────
    cache = ROOT / "data" / "processed" / f"features_len{args.raw_len}.npy"
    if cache.exists():
        print(f"Loading cached features: {cache}")
        feats_all = np.load(cache)
    else:
        print("Extracting features...")
        feats_all = []
        for id_ in tqdm(ids, desc="features"):
            p = BLOB_DIR / f"{id_}.bin"
            b = p.read_bytes() if p.exists() else b"\x00"
            f, _ = extract_features_from_bytes(b, mode="all", max_len=args.raw_len)
            feats_all.append(f.astype(np.float32))
        feats_all = np.stack(feats_all)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, feats_all)
        print(f"Saved features: {cache}")

    feat_dim = feats_all.shape[1]
    print(f"Feature dim: {feat_dim}")

    # ── K-fold CV ──────────────────────────────────────────────────────────
    all_fold_results = []

    # Plaintext-aware splitting
    if "plaintext_id" in df.columns:
        print("✅ Plaintext-aware fold splitting")
        unique_pids = df["plaintext_id"].unique()
        pid_fam_lab = np.array([
            family_labels[df["plaintext_id"] == p][0] for p in unique_pids
        ])
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True,
                               random_state=args.seed)
        fold_splits = []
        for tr_pi, va_pi in skf.split(unique_pids, pid_fam_lab):
            tr_pids = set(unique_pids[tr_pi])
            va_pids = set(unique_pids[va_pi])
            tr_idx  = np.where(df["plaintext_id"].isin(tr_pids))[0]
            va_idx  = np.where(df["plaintext_id"].isin(va_pids))[0]
            fold_splits.append((tr_idx, va_idx))
    else:
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True,
                               random_state=args.seed)
        fold_splits = list(skf.split(ids, cipher_labels))

    print(f"\n{'='*60}\nHierarchical {args.folds}-Fold CV\n{'='*60}")

    for fold, (tr_idx, va_idx) in enumerate(fold_splits, 1):
        print(f"\n{'─'*50}\nFold {fold}/{args.folds}\n{'─'*50}")

        tr_feats  = feats_all[tr_idx]
        va_feats  = feats_all[va_idx]
        tr_cipher = cipher_labels[tr_idx]
        va_cipher = cipher_labels[va_idx]
        tr_family = family_labels[tr_idx]
        va_family = family_labels[va_idx]

        clf = HierarchicalCipherClassifier(feat_dim, device, cipher_names)

        # Stage 1: family classification
        print("\n[Stage 1] Training family classifier...")
        s1_acc, s1_yt, s1_yp = clf.train_stage1(
            tr_feats, tr_family, va_feats, va_family,
            epochs=args.epochs, lr=args.lr, batch=args.batch,
            patience=args.patience
        )
        s1_f1 = precision_recall_fscore_support(
            s1_yt, s1_yp, average="macro", zero_division=0)[2]
        print(f"  Stage 1 → acc={s1_acc:.4f}  macro-F1={s1_f1:.4f}")
        print(classification_report(s1_yt, s1_yp,
                                     target_names=family_names_enc,
                                     digits=4, zero_division=0))

        # Stage 2: within-family classification
        print("\n[Stage 2] Training within-family classifiers...")
        s2_results = clf.train_stage2(
            tr_feats, tr_cipher, va_feats, va_cipher,
            cipher_names=cipher_names,
            epochs=args.epochs, lr=args.lr, batch=args.batch,
            patience=args.patience
        )

        # Full pipeline evaluation
        print("\n[Evaluation] Full hierarchical pipeline...")
        va_feats_t = torch.from_numpy(va_feats)
        all_probs  = clf.predict_proba(va_feats_t)
        final_preds = all_probs.argmax(axis=1)

        acc   = accuracy_score(va_cipher, final_preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            va_cipher, final_preds, average="weighted", zero_division=0)
        mf1 = precision_recall_fscore_support(
            va_cipher, final_preds, average="macro", zero_division=0)[2]

        print(f"\n Fold {fold} FINAL → acc={acc:.4f}  "
              f"weighted-F1={f1:.4f}  macro-F1={mf1:.4f}")
        print(classification_report(va_cipher, final_preds,
                                     target_names=cipher_names,
                                     digits=4, zero_division=0))

        all_fold_results.append({
            "fold": fold, "acc": acc, "prec": prec,
            "rec": rec,  "f1_weighted": f1, "f1_macro": mf1,
            "stage1_acc": s1_acc
        })

        # Save confusion matrix
        save_confusion_matrix(
            va_cipher, final_preds, cipher_names,
            REPORT_DIR / f"confusion_fold{fold}.png",
            title=f"Hierarchical Fold {fold} (acc={acc:.4f})"
        )

        # Save models
        clf.save(SAVE_DIR / f"fold{fold}")

    # ── Summary ──────────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_fold_results)
    results_df.to_csv(REPORT_DIR / "kfold_results.csv", index=False)

    print(f"\n{'='*60}")
    print(f"HIERARCHICAL {args.folds}-FOLD SUMMARY")
    print(f"{'='*60}")
    for col in ["acc", "f1_weighted", "f1_macro", "stage1_acc"]:
        print(f"  {col:<20}: {results_df[col].mean():.4f} "
              f"± {results_df[col].std():.4f}")
    print(f"{'='*60}")

    with open(REPORT_DIR / "final_metrics.json", "w") as f:
        json.dump({
            "mean_acc":        float(results_df["acc"].mean()),
            "std_acc":         float(results_df["acc"].std()),
            "mean_f1_weighted": float(results_df["f1_weighted"].mean()),
            "mean_f1_macro":   float(results_df["f1_macro"].mean()),
            "mean_stage1_acc": float(results_df["stage1_acc"].mean()),
            "num_folds": args.folds,
            "feat_dim": feat_dim,
        }, f, indent=2)

    print(f"\nAll results saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()

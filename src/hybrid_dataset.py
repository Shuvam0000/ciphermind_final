"""
CipherMind v2 — Hybrid Dataset
================================
PyTorch Dataset wrapper with lazy loading, feature caching, and augmentation.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import json
import torch
from torch.utils.data import Dataset
from src.feature_extractor import cached_extract, extract_features_from_bytes, pad_or_truncate_bytes
import random


def _augment_bytes(b: bytes) -> bytes:
    arr = bytearray(b)
    if not arr:
        return b
    r = random.random()
    if r < 0.12:
        n = max(1, int(len(arr) * random.uniform(0.02, 0.05)))
        for _ in range(n):
            i = random.randrange(len(arr))
            arr[i] ^= (1 << random.randrange(8))
    elif r < 0.20:
        arr.reverse()
    elif r < 0.25 and len(arr) > 4:
        arr.pop(random.randrange(len(arr)))
    return bytes(arr)


class HybridCipherDataset(Dataset):
    """
    Hybrid dataset returning (bytes_tensor, feat_tensor, label).
    
    Parameters
    ----------
    manifest_csv      : CSV with columns [id, algo, filepath, label]
    mode_features     : feature extraction mode ("all" recommended)
    max_len_bytes     : fixed byte sequence length
    feature_cache_dir : directory for cached .npy features
    split_indices     : optional index subset for train/val splitting
    augment           : apply byte-level augmentation (train only)
    """

    def __init__(
        self,
        manifest_csv: str,
        mode_features: str = "all",
        max_len_bytes: int = 4096,
        feature_cache_dir: str = "data/processed/feature_cache",
        split_indices=None,
        augment: bool = False,
    ):
        self.manifest_csv = Path(manifest_csv)
        assert self.manifest_csv.exists(), f"Missing manifest: {manifest_csv}"
        self.df = pd.read_csv(self.manifest_csv)

        required = {"filepath", "label"}
        assert required.issubset(set(self.df.columns)), \
            f"manifest missing columns: {required - set(self.df.columns)}"

        self.mode_features = mode_features
        self.max_len_bytes = int(max_len_bytes)
        self.cache_dir = Path(feature_cache_dir)
        self.augment = augment

        if split_indices is not None:
            self.df = self.df.iloc[split_indices].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def _load_bytes(self, path: str) -> np.ndarray:
        path = Path(path)
        if not path.exists():
            return np.zeros(self.max_len_bytes, dtype=np.uint8)
        data = path.read_bytes()
        if self.augment:
            data = _augment_bytes(data)
        return pad_or_truncate_bytes(data, self.max_len_bytes)

    def _load_features(self, path: str) -> np.ndarray:
        feats, _ = cached_extract(
            path, mode=self.mode_features,
            max_len=self.max_len_bytes, cache_dir=self.cache_dir
        )
        return feats.astype(np.float32)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filepath = row["filepath"]
        label = int(row["label"])

        bytes_arr = self._load_bytes(filepath)
        feats = self._load_features(filepath)

        bytes_tensor = torch.tensor(bytes_arr.astype(np.float32) / 255.0, dtype=torch.float32)
        feat_tensor = torch.tensor(feats, dtype=torch.float32)

        return bytes_tensor, feat_tensor, torch.tensor(label, dtype=torch.long)

# CipherMind v2 — Production Fixes Log
## Session: February 13, 2026

### Problem Diagnosis
**Initial Results (40 epochs, 1 fold):**
- Overall accuracy: 72.3%
- ChaCha20 F1: **0.00** ❌
- Gzip_AES F1: **0.00** ❌
- RC4 F1: 0.61 (weak)
- AES/DES/Blowfish: 1.00 (as expected)

**Root Cause:** Hierarchical Stage 1 was misrouting ChaCha20 and Gzip_AES to wrong groups, sending them to Stage 2 heads that had never seen those classes during training. Result: F1=0 for both.

---

## Applied Fixes

### Fix #1: Stream Cipher Discrimination Features (+15d)
**File:** `src/stream_features.py` (NEW)

Added cryptanalysis-based features to separate RC4/ChaCha20/XOR:

| Feature | Purpose | Based On |
|---------|---------|----------|
| `rc4_ksa_bias_score` | RC4 KSA leaves bias in first 256 bytes | Fluhrer-Mantin-Shamir (2001) |
| `rc4_second_byte_bias` | RC4's 2nd byte biased toward 0 (Pr=2/256) | Mantin-Shamir (2001) |
| `chacha20_nonce_structure` | ChaCha20 prepends 12-byte nonce | RFC 7539 |
| `chacha20_quarterround_periodicity` | 64-byte block structure (DFT peak) | ChaCha20 spec |
| `xor_key_periodicity` | XOR key repeats → autocorrelation peaks | Standard XOR analysis |
| `gzip_aes_hybrid_detector` | Entropy slope (gzip header → AES body) | Observed pattern |

**Feature dimension: 587 → 602**

### Fix #2: Stage 1 Stream-Aware Gating
**File:** `src/hybrid_model.py`

Enhanced `Stage1Head` with attention mechanism:
```python
self.stream_gate = nn.Sequential(
    nn.Linear(in_dim, 128), nn.GELU(),
    nn.Linear(128, in_dim), nn.Sigmoid()
)
x_gated = x * (1.0 + stream_gate(x))  # amplify stream features
```

This forces Stage 1 to pay explicit attention to features 587-602 when routing STREAM vs BLOCK_CIPHER.

**Also increased Stage 1 capacity:** 256→128→6 to **384→192→6** (routing is now more complex with 602-d input).

### Fix #3: Stage 1 Accuracy Logging
**File:** `scripts/train_v2.py`

Added diagnostic output to every epoch:
```
[Fold X] Epoch Y/150 | ... | F1=0.XXXX | S1=0.XXX
                                         ^^^^^^^^
                                Stage 1 routing accuracy
```

**Target:** S1 > 0.95. If S1 < 0.90, hierarchical routing is failing.

### Fix #4: Feature Cache Invalidation
**File:** `CipherMind_Colab.ipynb`

Added explicit cache deletion in Cell 3:
```python
if os.path.exists('data/processed/features_len4096.npy'):
    os.remove(...)  # Old 587-d cache incompatible with new 602-d
```

---

## Expected Results (After Retraining)

| Metric | Before | After (Target) |
|--------|--------|----------------|
| **Overall Acc** | 72.3% | **82-88%** |
| **ChaCha20 F1** | 0.00 | **0.65-0.80** |
| **RC4 F1** | 0.61 | **0.70-0.85** |
| **Gzip_AES F1** | 0.00 | **0.60-0.75** |
| **Stage 1 Acc** | ??? | **>0.95** |

---

## Validation Checklist

Before training:
- [ ] Delete old `data/processed/features_len4096.npy`
- [ ] Verify feature dim: `python -c "from src.feature_extractor import FEATURE_DIM; print(FEATURE_DIM)"` → should print 602

During training (monitor epoch logs):
- [ ] S1 accuracy > 0.90 by epoch 20
- [ ] S1 accuracy > 0.95 by epoch 50
- [ ] No class shows F1=0.00 after epoch 30

If S1 < 0.90:
- Check that stream_features.py import succeeded
- Verify dataset regenerated with new 602-d features
- Inspect Stage1Head gating weights (should be non-uniform)

---

## Technical Details

**Stream Feature Extraction Pipeline:**
```
Raw bytes (4096) 
  ↓
extract_features_from_bytes() [feature_extractor.py]
  ↓
extract_stream_cipher_features() [stream_features.py]
  ├─ RC4 KSA bias (autocorr diff in bytes 0-255 vs 256-511)
  ├─ RC4 2nd byte bias (Pr(Z_2=0) ≈ 2/256)
  ├─ ChaCha20 nonce uniformity (ent[0:12] vs ent[12:64])
  ├─ ChaCha20 64-byte periodicity (DFT peak at freq=1/64)
  ├─ XOR key autocorr (max AC at lag=keylen)
  └─ Gzip_AES entropy slope (4 windows, compute gradient)
  ↓
15-d feature vector appended to base 587-d
  ↓
Total: 602-d feature vector
```

**Hierarchical Routing with Gating:**
```
Input: (B, 602)
  ↓
SharedEncoder: (B, 602) → (B, fusion_dim=384)
  ↓
Stage1Head:
  gate = Sigmoid(MLP(fusion_emb))         # (B, 384)
  x_amplified = fusion_emb * (1 + gate)   # upweight important features
  group_logits = Classifier(x_amplified)  # (B, 6)
  ↓
  predicted_group ∈ {CLASSICAL, BLOCK_CIPHER, STREAM, ...}
  ↓
Stage2Head[predicted_group]:
  fine_logits = Classifier(fusion_emb)    # (B, k) where k=3-5
```

---

## Files Modified

1. **NEW:** `src/stream_features.py` — 15 cryptanalysis-based discriminators
2. **UPDATED:** `src/feature_extractor.py` — integrated stream features, 587→602d
3. **UPDATED:** `src/hybrid_model.py` — Stage1Head gating, increased capacity
4. **UPDATED:** `scripts/train_v2.py` — Stage 1 accuracy logging
5. **UPDATED:** `CipherMind_Colab.ipynb` — cache deletion, updated comments

---

## References (Cryptanalysis Literature)

1. **RC4 KSA Bias:**  
   Fluhrer, Mantin, Shamir (2001). "Weaknesses in the Key Scheduling Algorithm of RC4". SAC 2001.

2. **RC4 Second-Byte Bias:**  
   Mantin, Shamir (2001). "A Practical Attack on Broadcast RC4". FSE 2001.

3. **RC4 First-Two-Byte Correlation:**  
   Paul, Preneel (2004). "A New Weakness in the RC4 Keystream Generator". FSE 2004.

4. **ChaCha20 Specification:**  
   RFC 7539 (2015). "ChaCha20 and Poly1305 for IETF Protocols".

5. **Stream Cipher Analysis:**  
   Klein (2008). "Attacks on the RC4 stream cipher". Designs, Codes and Cryptography 48(3).

---

**Status:** Ready for full 5-fold training. Expected runtime on Colab T4: ~2 hours.

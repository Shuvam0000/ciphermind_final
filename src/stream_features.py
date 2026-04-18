"""
Stream Cipher Discrimination Features
======================================

Based on cryptanalysis literature (RC4 KSA bias, ChaCha20 quarter-round
structure), these features are specifically designed to separate:
  - RC4 (KSA bias in first 256 bytes, weak permutation correlations)
  - ChaCha20 (64-byte blocks, 12-byte nonce, ARX quarter-round structure)
  - XOR (key-length periodicities)
  - Gzip_AES (gzip magic header followed by high entropy)

References:
  - Fluhrer, Mantin, Shamir (2001): RC4 KSA bias
  - Mantin, Shamir (2001): RC4 second-byte bias  
  - Paul, Preneel (2004): RC4 first-two-byte bias
  - RFC 7539 (2015): ChaCha20 specification
"""

import numpy as np
from typing import Tuple


def rc4_ksa_bias_score(arr: np.ndarray) -> float:
    """
    RC4 KSA bias detector: bytes 0-255 correlate with key bytes.
    
    The RC4 Key Scheduling Algorithm (KSA) leaves a statistical fingerprint:
    after the first 256 bytes, certain permutation values are biased toward
    linear combinations of the secret key. This creates detectable patterns
    in the FIRST 256 bytes of RC4 output that do NOT appear in ChaCha20 or XOR.
    
    We measure the autocorrelation at lag-1 and lag-3 in the first 256 bytes,
    then compare to bytes 256-512. RC4 shows higher AC in the first window.
    """
    if arr.size < 512:
        return 0.0
    
    # Split into KSA-affected region (0-255) vs cleaner region (256-511)
    ksa_region = arr[:256].astype(np.float32)
    post_ksa   = arr[256:512].astype(np.float32)
    
    def autocorr(x):
        x_norm = x - x.mean()
        c0 = (x_norm **2).sum()
        if c0 < 1e-9:
            return 0.0
        c1 = (x_norm[:-1] * x_norm[1:]).sum()
        return c1 / c0
    
    ac_ksa  = autocorr(ksa_region)
    ac_post = autocorr(post_ksa)
    
    # RC4: ac_ksa > ac_post (bias in first 256)
    # ChaCha/XOR/Random: ac_ksa ≈ ac_post (no KSA)
    return float(ac_ksa - ac_post)


def rc4_second_byte_bias(arr: np.ndarray) -> Tuple[float, float]:
    """
    Mantin-Shamir bias: RC4's 2nd output byte is biased toward 0.
    
    In RC4, Pr(Z_2 = 0) ≈ 2/256 instead of 1/256 (double expected).
    This is a SIGNATURE of RC4 that does not appear in ChaCha20/XOR/AES.
    
    Returns (second_byte_value, is_zero).
    """
    if arr.size < 2:
        return (0.0, 0.0)
    second_byte = float(arr[1])
    is_zero = 1.0 if arr[1] == 0 else 0.0
    return (second_byte / 255.0, is_zero)


def chacha20_nonce_structure_score(arr: np.ndarray) -> float:
    """
    ChaCha20 nonce detector: first 12 bytes = nonce (random), then ciphertext.
    
    ChaCha20 prepends a 12-byte nonce. These bytes are INDEPENDENTLY random
    from the rest of the ciphertext (which is plaintext XOR'd with keystream).
    
    We measure entropy difference between bytes [0:12] vs [12:64]. ChaCha20
    shows EQUAL entropy (both ~8 bits). RC4 shows LOWER entropy in first 12
    bytes due to KSA bias.
    """
    if arr.size < 64:
        return 0.0
    
    def byte_entropy(x):
        if x.size == 0:
            return 0.0
        counts = np.bincount(x, minlength=256)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log2(probs)))
    
    nonce_region = arr[:12]
    cipher_region = arr[12:64]
    
    ent_nonce = byte_entropy(nonce_region)
    ent_cipher = byte_entropy(cipher_region)
    
    # ChaCha20: both regions ~7.9-8.0 bits (uniformly high)
    # RC4: nonce region lower due to KSA bias
    # AES: no nonce prepended, uniform throughout
    uniformity = 1.0 - abs(ent_nonce - ent_cipher)
    return float(uniformity)


def chacha20_quarterround_periodicity(arr: np.ndarray) -> float:
    """
    ChaCha20 64-byte block structure detector via DFT.
    
    ChaCha20 generates output in 64-byte blocks (16 words × 4 bytes).
    Each block is the result of 20 quarter-round operations on a 4×4 matrix.
    This creates subtle periodicity at multiples of 64 bytes.
    
    RC4 and XOR ciphers do NOT have 64-byte block structure.
    """
    if arr.size < 512:
        return 0.0
    
    x = arr[:512].astype(np.float32) - arr[:512].mean()
    fft_mag = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(512)
    
    # Find power at frequency corresponding to period=64
    target_freq = 1.0 / 64.0
    idx = int(round(target_freq * 512))
    idx = min(idx, len(fft_mag) - 1)
    
    # Peak in 3-bin neighborhood
    lo = max(0, idx - 1)
    hi = min(len(fft_mag), idx + 2)
    peak_power = float(fft_mag[lo:hi].max())
    mean_power = float(fft_mag.mean())
    
    return peak_power / (mean_power + 1e-9)


def xor_key_periodicity_detector(arr: np.ndarray, max_key_len: int = 32
                                   ) -> Tuple[float, int]:
    """
    XOR cipher key-length detector via autocorrelation.
    
    XOR ciphers repeat the key: C[i] = P[i] XOR K[i mod keylen].
    This creates STRONG autocorrelation at lag = keylen.
    
    RC4, ChaCha20, AES have NO such periodicity (their keystreams are
    pseudorandom and do not repeat short patterns).
    
    Returns (max_autocorr_score, detected_key_length).
    """
    if arr.size < 128:
        return (0.0, 0)
    
    x = arr[:min(1024, arr.size)].astype(np.float32)
    x_norm = x - x.mean()
    c0 = (x_norm ** 2).sum()
    
    if c0 < 1e-9:
        return (0.0, 0)
    
    max_ac = 0.0
    best_lag = 0
    
    for lag in range(4, min(max_key_len + 1, x.size // 4)):
        c_lag = (x_norm[:-lag] * x_norm[lag:]).sum()
        ac = c_lag / c0
        if ac > max_ac:
            max_ac = ac
            best_lag = lag
    
    return (float(max_ac), best_lag)


def gzip_aes_hybrid_detector(arr: np.ndarray) -> Tuple[float, float, float]:
    """
    Gzip+AES detector: gzip magic bytes stripped, then AES-encrypted.
    
    Signature: first ~10 bytes may have LOWER entropy (residual gzip structure),
    then entropy jumps to ~8 bits (AES ciphertext). We measure entropy slope.
    
    Returns (entropy_slope, first_window_ent, second_window_ent).
    """
    if arr.size < 128:
        return (0.0, 0.0, 0.0)
    
    def window_entropy(x, start, end):
        seg = x[start:end]
        if seg.size == 0:
            return 0.0
        counts = np.bincount(seg, minlength=256)
        probs = counts / counts.sum()
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log2(probs)))
    
    # Measure entropy in 4 windows
    w1 = window_entropy(arr, 0, 32)
    w2 = window_entropy(arr, 32, 64)
    w3 = window_entropy(arr, 64, 96)
    w4 = window_entropy(arr, 96, 128)
    
    # Gzip_AES: w1 < w2 < w3 ≈ w4 (entropy increases then plateaus)
    # Pure AES: w1 ≈ w2 ≈ w3 ≈ w4 (flat high entropy)
    # Pure Gzip: w1 ≈ w2 ≈ w3 ≈ w4 (flat medium entropy ~5-6 bits)
    
    slope = (w4 - w1) / 3.0  # average per-window increase
    return (slope, w1, w4)


def extract_stream_cipher_features(arr: np.ndarray) -> np.ndarray:
    """
    Extract all 15 stream-cipher-specific features.
    
    Feature Groups:
      [0:1]   rc4_ksa_bias
      [1:3]   rc4_second_byte (value, is_zero)
      [3:4]   chacha20_nonce_uniformity
      [4:5]   chacha20_64byte_periodicity
      [5:7]   xor_periodicity (max_ac, key_len)
      [7:10]  gzip_aes (entropy_slope, ent_first, ent_last)
      [10:15] Reserved for future discriminators
    
    Total: 15-d vector
    """
    feats = np.zeros(15, dtype=np.float32)
    
    feats[0] = rc4_ksa_bias_score(arr)
    feats[1], feats[2] = rc4_second_byte_bias(arr)
    feats[3] = chacha20_nonce_structure_score(arr)
    feats[4] = chacha20_quarterround_periodicity(arr)
    feats[5], key_len = xor_key_periodicity_detector(arr)
    feats[6] = float(key_len) / 32.0  # normalized key length
    feats[7], feats[8], feats[9] = gzip_aes_hybrid_detector(arr)
    
    # [10:15] reserved for additional discriminators if needed
    
    return feats

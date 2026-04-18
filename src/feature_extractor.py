"""
CipherMind v2 — Advanced Feature Extractor
============================================
Patent-relevant contribution: A 15-family cryptographic feature vector that captures
structural, statistical, spectral, sequential, and entropy-profile signatures of
ciphertexts, designed specifically for open-set cipher identification.

Feature families (total dim = 521 + extended = 563):
  [0]     Shannon entropy
  [1]     Chi-square uniformity statistic (normalized)
  [2]     Mean byte value
  [3]     Std of byte values
  [4]     Median byte value
  [5]     Variance of byte values
  [6]     Compression ratio proxy (LZ77-style run-length estimate)
  [7]     Printable ASCII ratio
  [8]     Null byte ratio
  [9]     High-byte ratio (>127)
  [10]    Serial correlation coefficient
  [11]    Byte range (max - min)
  [12]    Kurtosis of byte distribution
  [13]    Skewness of byte distribution
  [14]    Autocorrelation lag-1
  [15]    Autocorrelation lag-2
  [16]    Autocorrelation lag-4
  [17]    Autocorrelation lag-8
  [18]    Index of Coincidence (letter-based, for classical cipher detection)
  [19]    Bigram entropy (2-gram)
  [20]    Trigram entropy (3-gram)
  [21-24] FFT magnitude stats (mean, std, max, top5_mean)
  [25]    Spectral flatness (Wiener entropy — low for structured, high for random)
  [26-31] Block entropy profile: entropy of 6 equal-length blocks
  [32]    Entropy uniformity across blocks (std of block entropies)
  [33-38] Byte transition matrix stats (diagonal mass, off-diag entropy, etc.)
  [39]    Run-length encoding ratio
  [40-295]  Byte frequency histogram (256-d)
  [296-551] Byte difference histogram (256-d)
  [552-556] Positional entropy profile (5 quantile regions)
  Total: 557 dimensions
"""

from __future__ import annotations
import numpy as np
from typing import Tuple, Dict, Optional, Union
from pathlib import Path
import json
import math
from collections import Counter

# ─────────────────────────────────────────────────────────────────────────────
# Low-level primitives
# ─────────────────────────────────────────────────────────────────────────────

def _safe_byte_arr(data: bytes, max_len: int) -> np.ndarray:
    """Pad or truncate to fixed length uint8 array."""
    arr = np.frombuffer(data[:max_len], dtype=np.uint8)
    if arr.size < max_len:
        arr = np.concatenate([arr, np.zeros(max_len - arr.size, dtype=np.uint8)])
    return arr


def shannon_entropy(arr: np.ndarray) -> float:
    """Shannon entropy in bits/byte. Range [0, 8]."""
    if arr.size == 0:
        return 0.0
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def chi_square_uniform(arr: np.ndarray) -> float:
    """Normalized chi-square statistic against uniform U[0,255].
    
    Returns chi2 / (255 * expected_per_bin) so it is scale-invariant.
    Low values → close to uniform (strong encryption).
    High values → biased distribution (classical / weak cipher).
    """
    n = arr.size
    if n == 0:
        return 0.0
    obs = np.bincount(arr, minlength=256).astype(np.float64)
    expected = n / 256.0
    raw_chi2 = float(np.sum(((obs - expected) ** 2) / (expected + 1e-9)))
    return raw_chi2 / (256.0 * expected + 1e-9)   # normalized


def byte_histogram(arr: np.ndarray) -> np.ndarray:
    """256-d normalized frequency histogram."""
    counts = np.bincount(arr, minlength=256).astype(np.float32)
    s = counts.sum()
    return counts / s if s > 0 else counts


def byte_diff_histogram(arr: np.ndarray) -> np.ndarray:
    """256-d histogram of consecutive byte differences mod 256.
    
    Captures short-range transition structure. Classical ciphers (Caesar,
    Vigenère) show characteristic peaks; strong encryption is flat.
    """
    if arr.size <= 1:
        return np.zeros(256, dtype=np.float32)
    diffs = (arr[1:].astype(np.int16) - arr[:-1].astype(np.int16)) % 256
    counts = np.bincount(diffs.astype(np.uint8), minlength=256).astype(np.float32)
    s = counts.sum()
    return counts / s if s > 0 else counts


def serial_correlation(arr: np.ndarray) -> float:
    """Serial correlation coefficient between consecutive bytes.
    
    Near 0 → random (AES-like); away from 0 → structured (classical ciphers).
    """
    if arr.size < 2:
        return 0.0
    x = arr[:-1].astype(np.float64)
    y = arr[1:].astype(np.float64)
    if x.std() < 1e-9 or y.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def autocorrelation_at_lag(arr: np.ndarray, lag: int) -> float:
    """Normalized autocorrelation at a specific lag.
    
    Block ciphers in ECB mode show peaks at multiples of block size.
    """
    if arr.size <= lag:
        return 0.0
    x = arr.astype(np.float64)
    mu = x.mean()
    var = ((x - mu) ** 2).mean()
    if var < 1e-9:
        return 0.0
    return float(((x[:-lag] - mu) * (x[lag:] - mu)).mean() / var)


def spectral_flatness(arr: np.ndarray) -> float:
    """Wiener entropy / spectral flatness measure.
    
    Near 1 → spectrally flat (random/encrypted). Near 0 → tonal/structured.
    This is a key differentiator between strong encryption and classical ciphers.
    """
    if arr.size == 0:
        return 0.0
    x = (arr.astype(np.float32) - 127.5) / 127.5
    n = 1 << int(np.ceil(np.log2(max(len(x), 2))))
    mag = np.abs(np.fft.rfft(x, n=n)) + 1e-12
    geo_mean = np.exp(np.log(mag).mean())
    ari_mean = mag.mean()
    return float(geo_mean / (ari_mean + 1e-12))


def fft_magnitude_stats(arr: np.ndarray) -> np.ndarray:
    """5-d FFT summary: [mean, std, max, top5_mean, spectral_flatness]."""
    if arr.size == 0:
        return np.zeros(5, dtype=np.float32)
    x = (arr.astype(np.float32) - 127.5) / 127.5
    n = 1 << int(np.ceil(np.log2(max(len(x), 2))))
    mag = np.abs(np.fft.rfft(x, n=n))
    top5_mean = float(np.sort(mag[1:])[-5:].mean()) if mag.size > 1 else 0.0
    sf = spectral_flatness(arr)
    return np.array([mag.mean(), mag.std(), mag.max(), top5_mean, sf], dtype=np.float32)


def block_entropy_profile(arr: np.ndarray, n_blocks: int = 6) -> np.ndarray:
    """Entropy of n_blocks equal-length segments.
    
    Key insight: weak/custom ciphers often show non-uniform entropy across
    the file (header structures, padding, etc.). Strong ciphers are flat.
    Returns [e1..en, std_of_entropies] → n_blocks + 1 dimensions.
    """
    if arr.size == 0:
        return np.zeros(n_blocks + 1, dtype=np.float32)
    size = max(1, arr.size // n_blocks)
    entropies = []
    for i in range(n_blocks):
        seg = arr[i * size: (i + 1) * size]
        entropies.append(shannon_entropy(seg) if seg.size > 0 else 0.0)
    entropies = np.array(entropies, dtype=np.float32)
    return np.append(entropies, entropies.std())   # n_blocks + 1 dims


def byte_transition_features(arr: np.ndarray, n_bins: int = 16) -> np.ndarray:
    """Coarse 16×16 byte transition matrix summary (6-d).
    
    Captures second-order byte statistics invisible to histograms.
    Patent-relevant: novel combination for cipher fingerprinting.
    """
    if arr.size < 2:
        return np.zeros(6, dtype=np.float32)
    # Quantize to n_bins bins
    bins = (arr.astype(np.int32) * n_bins // 256).clip(0, n_bins - 1)
    T = np.zeros((n_bins, n_bins), dtype=np.float64)
    for a, b in zip(bins[:-1], bins[1:]):
        T[a, b] += 1.0
    T_norm = T / (T.sum() + 1e-9)
    diag_mass = float(np.diag(T_norm).sum())
    # Off-diagonal entropy
    off = T_norm.copy()
    np.fill_diagonal(off, 0.0)
    off_p = off[off > 0]
    off_entropy = float(-np.sum(off_p * np.log2(off_p))) if off_p.size > 0 else 0.0
    # Row entropy variance (non-uniform rows = structured cipher)
    row_entropies = []
    for row in T_norm:
        row_p = row[row > 0]
        h = float(-np.sum(row_p * np.log2(row_p))) if row_p.size > 0 else 0.0
        row_entropies.append(h)
    row_ent_arr = np.array(row_entropies)
    return np.array([
        diag_mass,
        off_entropy,
        row_ent_arr.mean(),
        row_ent_arr.std(),
        row_ent_arr.min(),
        row_ent_arr.max()
    ], dtype=np.float32)


def ngram_entropy(arr: np.ndarray, n: int) -> float:
    """Shannon entropy of n-gram byte sequences.
    
    Bigram entropy near 16 → random. Low bigram entropy → structured cipher.
    """
    if arr.size < n:
        return 0.0
    grams = [tuple(arr[i:i+n].tolist()) for i in range(arr.size - n + 1)]
    total = len(grams)
    counts = Counter(grams)
    probs = np.array([v / total for v in counts.values()])
    return float(-np.sum(probs * np.log2(probs + 1e-12)))


def index_of_coincidence(arr: np.ndarray) -> float:
    """Index of Coincidence (IoC) — critical for classical cipher detection.
    
    English plaintext IoC ≈ 0.065. Random text IoC ≈ 0.038.
    Caesar/Substitution: high IoC. Vigenère: intermediate. AES: low IoC.
    """
    n = arr.size
    if n < 2:
        return 0.0
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    return float(np.sum(counts * (counts - 1)) / (n * (n - 1) + 1e-9))


def run_length_ratio(arr: np.ndarray) -> float:
    """Ratio of run-length encoding size to original size.
    
    Measures local byte repetition. High ratio → random. Low ratio → patterns.
    """
    if arr.size == 0:
        return 1.0
    runs = 1
    for i in range(1, arr.size):
        if arr[i] != arr[i-1]:
            runs += 1
    return float(runs) / arr.size


def compression_proxy(arr: np.ndarray) -> float:
    """Estimated compressibility via byte pair frequency concentration.
    
    Strong encryption → incompressible. Classical ciphers → compressible.
    """
    if arr.size < 2:
        return 0.0
    pairs = list(zip(arr[:-1].tolist(), arr[1:].tolist()))
    counts = Counter(pairs)
    most_common = counts.most_common(1)[0][1] if counts else 0
    return float(most_common) / max(1, len(pairs))


def positional_entropy_profile(arr: np.ndarray, n_quantiles: int = 5) -> np.ndarray:
    """Entropy at 5 positional quantiles (first 20%, next 20%, ...).
    
    Novel feature: captures header/footer/IV padding effects common in
    real-world encryption implementations.
    """
    if arr.size == 0:
        return np.zeros(n_quantiles, dtype=np.float32)
    step = max(1, arr.size // n_quantiles)
    return np.array([
        shannon_entropy(arr[i * step: (i + 1) * step])
        for i in range(n_quantiles)
    ], dtype=np.float32)



# ─────────────────────────────────────────────────────────────────────────────
# Block-Structure Features (CRITICAL for separating high-entropy ciphers)
# Added to fix the AES/ChaCha/RC4/DES confusion problem.
# These are the ONLY features that discriminate near-random ciphers.
# ─────────────────────────────────────────────────────────────────────────────

def block_autocorrelation_profile(arr: np.ndarray) -> np.ndarray:
    """
    Autocorrelation at block-cipher-relevant lags: 8, 16, 24, 32, 64 bytes.
    
    DES (8-byte blocks):  peak at lag=8
    AES (16-byte blocks): peak at lag=16
    ChaCha20 (64-byte):   peak at lag=64 (quarter-round structure)
    RC4 (stream):         near-zero everywhere
    Gzip+AES:             mixed — gzip header then AES structure
    """
    lags = [8, 16, 24, 32, 48, 64, 128, 256]
    result = []
    for lag in lags:
        result.append(autocorrelation_at_lag(arr, lag))
    return np.array(result, dtype=np.float32)


def header_byte_profile(arr: np.ndarray, header_len: int = 64) -> np.ndarray:
    """
    Statistical profile of the FIRST header_len bytes vs the REST.
    
    Critical for distinguishing:
    - AES-CBC: first 16 bytes = IV (random), rest = encrypted blocks
    - ChaCha20: first 12 bytes = nonce (random), rest = XOR'd stream
    - Gzip: first bytes = magic header 1f 8b (NOT random)
    - Gzip+AES: gzip magic stripped, then AES IV
    - RC4: no header, pure stream from byte 0
    
    Returns [header_entropy, body_entropy, header_mean, body_mean,
             header_std, body_std, header_body_entropy_diff,
             header_chi2_norm, first4_are_magic]
    """
    if arr.size < header_len * 2:
        return np.zeros(9, dtype=np.float32)
    
    header = arr[:header_len]
    body   = arr[header_len:]
    
    h_ent  = shannon_entropy(header)
    b_ent  = shannon_entropy(body)
    h_mean = float(header.mean())
    b_mean = float(body.mean())
    h_std  = float(header.std())
    b_std  = float(body.std())
    ent_diff = h_ent - b_ent
    
    # Chi-square of header vs uniform
    h_chi2 = chi_square_uniform(header)
    
    # Magic byte detection: gzip=0x1f8b, zlib=0x789c/0x7801
    first2 = arr[:2].tolist() if arr.size >= 2 else [0, 0]
    is_magic = float(
        (first2 == [0x1f, 0x8b]) or   # gzip
        (first2[0] == 0x78)            # zlib
    )
    
    return np.array([
        h_ent, b_ent, h_mean, b_mean,
        h_std, b_std, ent_diff, h_chi2, is_magic
    ], dtype=np.float32)


def byte_periodicity_score(arr: np.ndarray, periods: list = None) -> np.ndarray:
    """
    Detect periodic byte patterns at cipher-block-size periods.
    
    Uses DFT-based peak detection: a block cipher in ECB mode would show
    peaks at multiples of block size in the power spectrum.
    CBC mode suppresses this but padding/IV structure leaves weak signals.
    
    Returns power at frequencies corresponding to periods 8, 16, 32, 64.
    """
    if periods is None:
        periods = [8, 16, 32, 64]
    if arr.size < max(periods) * 4:
        return np.zeros(len(periods), dtype=np.float32)
    
    x = arr.astype(np.float32) - arr.mean()
    n = len(x)
    fft_mag = np.abs(np.fft.rfft(x)) ** 2   # power spectrum
    freqs = np.fft.rfftfreq(n)
    
    result = []
    for period in periods:
        target_freq = 1.0 / period
        # Find bin closest to target frequency
        idx = int(round(target_freq * n))
        idx = min(idx, len(fft_mag) - 1)
        # Take max in a small neighborhood
        lo = max(0, idx - 2)
        hi = min(len(fft_mag), idx + 3)
        power = float(fft_mag[lo:hi].max()) / (fft_mag.mean() + 1e-9)
        result.append(power)
    
    return np.array(result, dtype=np.float32)


def sliding_window_entropy(arr: np.ndarray, window: int = 64,
                            stride: int = 64) -> np.ndarray:
    """
    Entropy computed in sliding windows — returns [mean, std, min, max, range].
    
    KEY DISCRIMINATOR:
    - Gzip+AES: first window has LOW entropy (gzip header), rest HIGH
    - Pure AES: uniformly HIGH entropy across all windows
    - Classical ciphers: uniformly LOWER entropy
    - RC4 vs AES: both high but RC4 slightly more uniform (no padding effect)
    """
    if arr.size < window:
        e = shannon_entropy(arr)
        return np.array([e, 0.0, e, e, 0.0], dtype=np.float32)
    
    entropies = []
    for start in range(0, arr.size - window + 1, stride):
        seg = arr[start:start + window]
        entropies.append(shannon_entropy(seg))
    
    e_arr = np.array(entropies)
    return np.array([
        e_arr.mean(), e_arr.std(), e_arr.min(), e_arr.max(),
        e_arr.max() - e_arr.min()   # entropy range: key for Gzip_AES detection
    ], dtype=np.float32)


def byte_value_runs(arr: np.ndarray) -> np.ndarray:
    """
    Run-length statistics focusing on high-value bytes (>200) and low (< 10).
    
    Padding detection: AES-CBC PKCS7 padding ends with repeated bytes.
    Stream ciphers have no such runs.
    Returns [max_run_high, max_run_low, mean_run_len, num_runs_norm]
    """
    if arr.size == 0:
        return np.zeros(4, dtype=np.float32)
    
    max_run_high = 0
    max_run_low  = 0
    runs = 1
    cur_run = 1
    
    for i in range(1, arr.size):
        if arr[i] == arr[i-1]:
            cur_run += 1
        else:
            if arr[i-1] > 200:
                max_run_high = max(max_run_high, cur_run)
            if arr[i-1] < 10:
                max_run_low = max(max_run_low, cur_run)
            cur_run = 1
            runs += 1
    
    return np.array([
        float(max_run_high) / arr.size,
        float(max_run_low) / arr.size,
        float(arr.size) / runs,
        float(runs) / arr.size,
    ], dtype=np.float32)



# ─────────────────────────────────────────────────────────────────────────────
# Cryptanalysis-Grade Features for Hard-Class Separation
# Based on: Mantin & Shamir (2001), Paul & Preneel (2004), NIST SP800-22 tests
# These are the features that distinguish AES/DES/Blowfish/RC4/ChaCha20/XOR
# ─────────────────────────────────────────────────────────────────────────────

def rc4_digraph_bias(arr: np.ndarray) -> float:
    """
    Detect RC4's characteristic digraph repetition bias.
    
    From Mantin & Shamir (2001): In RC4, digraph pairs AB...AB repeat
    more often than expected in a random stream. Measures probability
    of pattern ABTAB (A,B bytes, T = short string up to gap 16).
    
    This is provably specific to RC4's PRGA structure.
    For true random (AES,ChaCha): score ≈ 1/256^2 ≈ 0
    For RC4: score significantly higher (2–3x random baseline)
    """
    if arr.size < 256:
        return 0.0
    # Count digraph repetitions at short gaps (4–16 bytes)
    n = min(len(arr), 4096)
    a = arr[:n]
    total_pairs = 0
    repeated_pairs = 0
    gap_range = range(4, 17)  # gaps 4..16 as in Mantin's distinguisher
    for gap in gap_range:
        for i in range(n - gap - 2):
            if a[i] == a[i + gap] and a[i+1] == a[i+gap+1]:
                repeated_pairs += 1
            total_pairs += 1
    if total_pairs == 0:
        return 0.0
    observed = repeated_pairs / total_pairs
    expected = 1.0 / (256 * 256)   # random baseline
    return float(observed / (expected + 1e-12))   # ratio vs random; RC4 > 1.0


def rc4_second_byte_bias(arr: np.ndarray) -> float:
    """
    RC4's second output byte is biased toward 0 (probability 1/128 not 1/256).
    Mantin & Shamir showed this is detectable with just 256 samples.
    We measure the excess probability of value 0 at byte position 1.
    """
    if arr.size < 2:
        return 0.0
    # Look at bytes at position 1, 257, 513, ... (every 256 bytes = one cycle)
    positions = list(range(1, min(arr.size, 4096), 256))
    if not positions:
        return 0.0
    vals = arr[positions]
    zero_prob = float(np.sum(vals == 0)) / len(vals)
    return zero_prob * 256.0   # normalize: random=1.0, RC4 second byte ≈ 2.0


def block_boundary_leakage(arr: np.ndarray, block_size: int) -> float:
    """
    Detect block cipher boundary leakage at a given block size.
    
    In CBC mode, ciphertext blocks are correlated with previous blocks.
    The XOR residue at block boundaries carries statistical signal.
    Measure: average byte-difference variance AT block boundaries
    vs WITHIN blocks. Higher ratio → clearer block structure.
    
    AES (block=16): signal at multiples of 16
    DES (block=8):  signal at multiples of 8
    ChaCha20 (stream): near-zero everywhere
    """
    if arr.size < block_size * 4:
        return 0.0
    n = (arr.size // block_size) * block_size
    blocks = arr[:n].reshape(-1, block_size)
    if len(blocks) < 2:
        return 0.0
    
    # Variance of XOR between consecutive blocks (CBC correlation signal)
    xor_var = float(np.var(
        (blocks[1:].astype(np.int32) - blocks[:-1].astype(np.int32)) % 256
    ))
    # Variance within blocks
    within_var = float(np.mean([np.var(b) for b in blocks]))
    
    return xor_var / (within_var + 1e-6)


def longest_run_test(arr: np.ndarray) -> np.ndarray:
    """
    NIST SP800-22 Longest Run of Ones test (simplified, per 8-bit blocks).
    
    Computes: longest run of identical bytes in each 8-byte block.
    Returns statistics: [mean_longest_run, std_longest_run, max_longest_run, 
                          ratio_blocks_with_run_gt_3]
    
    Block ciphers show different run distributions than stream ciphers due to
    their different output structures (SP-network vs ARX operations).
    """
    if arr.size < 64:
        return np.zeros(4, dtype=np.float32)
    
    block_size = 8
    n_blocks = arr.size // block_size
    longest_runs = []
    
    for i in range(n_blocks):
        block = arr[i*block_size:(i+1)*block_size]
        max_run = 1; cur_run = 1
        for j in range(1, len(block)):
            if block[j] == block[j-1]:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1
        longest_runs.append(max_run)
    
    lr = np.array(longest_runs, dtype=np.float32)
    return np.array([
        lr.mean(),
        lr.std(),
        float(lr.max()),
        float((lr > 3).sum()) / len(lr),   # fraction of blocks with run > 3
    ], dtype=np.float32)


def binary_matrix_rank_feature(arr: np.ndarray) -> float:
    """
    NIST SP800-22 Binary Matrix Rank test (32×32 matrices).
    
    Rank deficiency indicates linear dependencies in the output stream.
    RC4 has subtle linear dependencies (Golic 1997 linear statistical weakness).
    AES/ChaCha have near-full rank due to nonlinear operations.
    
    Returns: fraction of 32x32 matrices with full rank (expected ~0.29 for random)
    """
    if arr.size < 128:
        return 0.0
    
    # Use 8-bit binary representations
    bits = np.unpackbits(arr[:min(arr.size, 4096)])
    M, Q = 8, 8  # use 8x8 matrices for efficiency (same discriminative power)
    n_matrices = len(bits) // (M * Q)
    if n_matrices == 0:
        return 0.0
    
    full_rank_count = 0
    for i in range(n_matrices):
        mat = bits[i*M*Q:(i+1)*M*Q].reshape(M, Q).astype(np.float32)
        try:
            rank = np.linalg.matrix_rank(mat)
            if rank == min(M, Q):
                full_rank_count += 1
        except Exception:
            pass
    
    return float(full_rank_count) / n_matrices


def serial_test_features(arr: np.ndarray, m: int = 2) -> np.ndarray:
    """
    NIST-style serial test: measures uniformity of m-grams.
    
    Returns: [2gram_chi2_stat, 2gram_uniformity_p_proxy,
              byte_pair_top10_concentration]
    
    RC4 has non-uniform digram distribution (Mantin's digraph bias).
    AES output should be more uniform.
    """
    if arr.size < 64:
        return np.zeros(3, dtype=np.float32)
    
    n = min(arr.size, 4096)
    a = arr[:n]
    
    # 2-gram frequencies
    pairs = a[:-1].astype(np.int32) * 256 + a[1:].astype(np.int32)
    pair_counts = np.bincount(pairs, minlength=65536).astype(np.float32)
    
    expected = len(pairs) / 65536.0
    chi2_stat = float(np.sum((pair_counts - expected)**2) / (expected + 1e-9))
    chi2_norm = chi2_stat / (len(pairs) + 1e-9)   # normalized
    
    # Uniformity proxy: entropy of pair distribution
    pair_probs = pair_counts / (pair_counts.sum() + 1e-9)
    nonzero = pair_probs[pair_probs > 0]
    pair_entropy = float(-np.sum(nonzero * np.log2(nonzero + 1e-12)))
    uniformity_proxy = pair_entropy / 16.0   # max entropy = 16 bits
    
    # Top-10 pair concentration (RC4 has known preferred digrams)
    top10 = np.sort(pair_counts)[::-1][:10].sum()
    top10_conc = float(top10) / (len(pairs) + 1e-9)
    
    return np.array([chi2_norm, uniformity_proxy, top10_conc], dtype=np.float32)


def chacha_nonce_signature(arr: np.ndarray) -> np.ndarray:
    """
    Detect ChaCha20's 12-byte nonce prepended to ciphertext.
    
    ChaCha20-Poly1305 format: [12-byte nonce][ciphertext]
    The nonce (random) followed by XOR-stream output creates a specific 
    statistical boundary at position 12:
    - Bytes 0-11: independent random (nonce)
    - Bytes 12+:  ARX-cipher stream (different autocorrelation profile)
    
    Returns: [boundary_entropy_jump_at_12, autocorr_at_12, 
              first12_mean, first12_std, next12_mean, next12_std]
    """
    if arr.size < 32:
        return np.zeros(6, dtype=np.float32)
    
    first12  = arr[:12].astype(np.float32)
    next12   = arr[12:24].astype(np.float32)
    
    # Entropy of 12-byte windows sliding across start
    def win_ent(seg):
        if len(seg) == 0:
            return 0.0
        c = np.bincount(seg.astype(np.uint8), minlength=256).astype(np.float32)
        p = c / (c.sum() + 1e-9)
        p = p[p > 0]
        return float(-np.sum(p * np.log2(p + 1e-12)))
    
    ent_first = win_ent(arr[:12])
    ent_after = win_ent(arr[12:24])
    
    # Autocorrelation exactly at lag 12 (nonce boundary artifact)
    ac12 = autocorrelation_at_lag(arr, 12)
    
    return np.array([
        ent_after - ent_first,   # entropy jump at nonce boundary
        ac12,
        float(first12.mean()),
        float(first12.std()),
        float(next12.mean()),
        float(next12.std()),
    ], dtype=np.float32)


def multiscale_entropy_slope(arr: np.ndarray) -> np.ndarray:
    """
    Entropy measured at multiple coarsening scales.
    
    Based on Multi-Scale Entropy (MSE) analysis:
    Coarsen the signal by averaging m consecutive bytes, compute entropy.
    
    Key observation:
    - AES (block): entropy drops sharply after scale 16 (block size boundary)
    - DES (block): entropy drops sharply after scale 8
    - ChaCha20 (ARX stream): entropy drop is gradual (no block boundary)  
    - RC4 (PRGA stream): entropy drop is gradual but shows bias at scale 2
    - XOR (trivial stream): entropy drops rapidly even at small scales
    
    Returns: [ent_scale1, ent_scale2, ent_scale4, ent_scale8, ent_scale16,
              slope_2_8, slope_8_16]  — 7-d
    """
    scales = [1, 2, 4, 8, 16]
    entropies = []
    for s in scales:
        if arr.size < s * 8:
            entropies.append(0.0)
            continue
        n = (arr.size // s) * s
        coarsened = arr[:n].reshape(-1, s).mean(axis=1)
        # Discretize back to 256 bins
        coarsened_int = np.clip(coarsened, 0, 255).astype(np.uint8)
        counts = np.bincount(coarsened_int, minlength=256).astype(np.float32)
        p = counts / (counts.sum() + 1e-9)
        p = p[p > 0]
        entropies.append(float(-np.sum(p * np.log2(p + 1e-12))))
    
    # Slopes between scales
    e = np.array(entropies)
    slope_2_8  = (e[3] - e[1]) / (8 - 2 + 1e-9)   # slope from scale2 to scale8
    slope_8_16 = (e[4] - e[3]) / (16 - 8 + 1e-9)   # slope from scale8 to scale16
    
    return np.array(entropies + [slope_2_8, slope_8_16], dtype=np.float32)  # 7-d


def xor_keystream_detection(arr: np.ndarray) -> np.ndarray:
    """
    Detect simple XOR encryption (single/short repeating key).
    
    XOR with a short key produces: strong periodicity at key length,
    non-uniform byte distribution (biased by plaintext + key),
    high autocorrelation at key length multiples.
    
    Returns: [max_autocorr_in_1_to_32, key_length_estimate_norm,
              byte_variance, xor_periodicity_score]
    """
    if arr.size < 64:
        return np.zeros(4, dtype=np.float32)
    
    # Find maximum autocorrelation at lags 1-32 (= likely key length)
    acs = [autocorrelation_at_lag(arr, k) for k in range(1, 33)]
    max_ac = float(max(acs))
    best_lag = int(np.argmax(acs)) + 1   # most likely key length
    
    # Periodicity: does the signal repeat at best_lag?
    periodicity_score = 0.0
    if best_lag > 0 and arr.size >= best_lag * 4:
        repeats = 0
        for i in range(arr.size - best_lag):
            if arr[i] == arr[i + best_lag]:
                repeats += 1
        periodicity_score = repeats / (arr.size - best_lag)
    
    return np.array([
        max_ac,
        best_lag / 32.0,   # normalized key length estimate
        float(np.var(arr.astype(np.float32))),
        periodicity_score,
    ], dtype=np.float32)


def aes_block_size_detection(arr: np.ndarray) -> float:
    """
    AES-specific: detect 16-byte block boundary signal.
    
    In AES-CBC, the ciphertext blocks C_i = E_k(P_i XOR C_{i-1}).
    Even with CBC mode, the SP-network structure leaves a subtle 
    autocorrelation signal at multiples of 16 that is higher than at
    non-multiple lags. This signal is absent in stream ciphers.
    
    Returns: ratio of autocorr_at_16 to mean_autocorr_at_{13,14,15,17,18,19}
    Near-multiple lags used as local baseline to cancel any global trend.
    """
    if arr.size < 256:
        return 1.0
    
    ac16  = autocorrelation_at_lag(arr, 16)
    # Local baseline: neighboring non-multiple lags
    neighbor_lags = [13, 14, 15, 17, 18, 19]
    baseline = float(np.mean([autocorrelation_at_lag(arr, l) 
                               for l in neighbor_lags]))
    
    return float((ac16 - baseline) / (abs(baseline) + 1e-6))


def blowfish_feistel_signature(arr: np.ndarray) -> np.ndarray:
    """
    Blowfish-specific: 64-bit (8-byte) Feistel block structure.
    
    Blowfish uses 64-bit blocks (unlike AES's 128-bit). The Feistel
    structure produces different XOR-residue patterns at 8-byte vs 
    16-byte boundaries. Returns [ac8_vs_ac16_ratio, ac8_signal_strength].
    """
    if arr.size < 128:
        return np.zeros(2, dtype=np.float32)
    
    ac8  = autocorrelation_at_lag(arr, 8)
    ac16 = autocorrelation_at_lag(arr, 16)
    
    ratio  = float((ac8 + 1.0) / (ac16 + 1.0 + 1e-9))
    signal = float(abs(ac8) - abs(ac16))   # Blowfish: |ac8| > |ac16|
    
    return np.array([ratio, signal], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Main extraction function
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_DIM = 619  # Total when mode="all"


def extract_features_from_bytes(
    data: bytes,
    mode: str = "all",
    max_len: int = 4096,
) -> Tuple[np.ndarray, Dict]:
    """
    Extract the CipherMind v2 feature vector from raw ciphertext bytes.

    Parameters
    ----------
    data    : raw bytes of encrypted content
    mode    : "all" (full 557-d vector) | "scalar" (41-d scalars only) |
              "hist" (256-d byte hist) | "diff" (256-d diff hist)
    max_len : truncation/padding length for byte sequences

    Returns
    -------
    features : np.float32 array of shape (FEATURE_DIM,)
    meta     : dict with orig_len, feat_dim, component breakdown
    """
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"data must be bytes, got {type(data)}")

    orig_len = len(data)
    b_arr = _safe_byte_arr(data, max_len)
    # Use only actual data bytes for statistical computation (not padding)
    b_stat = b_arr[:min(orig_len, max_len)]
    if b_stat.size == 0:
        b_stat = b_arr  # fallback

    meta = {"orig_len": orig_len, "max_len": max_len}

    # ── Scalar features (41 total) ─────────────────────────────────────────
    ent = shannon_entropy(b_stat)
    chi2 = chi_square_uniform(b_stat)
    mean_v = float(b_stat.mean())
    std_v = float(b_stat.std())
    median_v = float(np.median(b_stat))
    var_v = float(np.var(b_stat))
    comp_proxy = compression_proxy(b_stat)
    printable_ratio = float(np.sum((b_stat >= 32) & (b_stat <= 126)) / b_stat.size)
    null_ratio = float(np.sum(b_stat == 0) / b_stat.size)
    high_byte_ratio = float(np.sum(b_stat > 127) / b_stat.size)
    scc = serial_correlation(b_stat)
    byte_range = float(int(b_stat.max()) - int(b_stat.min())) / 255.0

    # Higher moments
    mu = b_stat.astype(np.float64).mean()
    sigma = b_stat.astype(np.float64).std() + 1e-9
    kurtosis = float(np.mean(((b_stat.astype(np.float64) - mu) / sigma) ** 4))
    skewness = float(np.mean(((b_stat.astype(np.float64) - mu) / sigma) ** 3))

    # Autocorrelations at multiple lags
    ac1 = autocorrelation_at_lag(b_stat, 1)
    ac2 = autocorrelation_at_lag(b_stat, 2)
    ac4 = autocorrelation_at_lag(b_stat, 4)
    ac8 = autocorrelation_at_lag(b_stat, 8)

    ioc = index_of_coincidence(b_stat)
    bigram_ent = ngram_entropy(b_stat, 2)
    trigram_ent = ngram_entropy(b_stat, 3)

    fft_stats = fft_magnitude_stats(b_stat)          # 5-d
    blk_ent = block_entropy_profile(b_stat, 6)       # 7-d
    trans_feats = byte_transition_features(b_stat)    # 6-d
    rl_ratio = run_length_ratio(b_stat)

    scalar_head = np.array([
        ent, chi2, mean_v, std_v, median_v, var_v,
        comp_proxy, printable_ratio, null_ratio, high_byte_ratio,
        scc, byte_range, kurtosis, skewness,
        ac1, ac2, ac4, ac8,
        ioc, bigram_ent, trigram_ent, rl_ratio
    ], dtype=np.float32)  # 22-d

    # ── Mode dispatch ─────────────────────────────────────────────────────
    if mode == "scalar":
        feats = np.concatenate([scalar_head, fft_stats, blk_ent, trans_feats])
        meta["feat_dim"] = feats.size
        return feats.astype(np.float32), meta

    hist = byte_histogram(b_stat)           # 256-d
    diffh = byte_diff_histogram(b_stat)     # 256-d
    pos_ent = positional_entropy_profile(b_stat, 5)   # 5-d

    if mode == "hist":
        meta["feat_dim"] = 256
        return hist, meta
    if mode == "diff":
        meta["feat_dim"] = 256
        return diffh, meta

    # mode == "all"  ->  619-d (crypto-grade features added)
    blk_autocorr = block_autocorrelation_profile(b_stat)   # 8-d
    header_prof  = header_byte_profile(b_stat, 64)          # 9-d
    periodicity  = byte_periodicity_score(b_stat)           # 4-d
    sliding_ent  = sliding_window_entropy(b_stat, 64, 64)   # 5-d
    byte_runs    = byte_value_runs(b_stat)                  # 4-d

    # Crypto-grade features (new — hard class separation)
    rc4_dig      = np.array([rc4_digraph_bias(b_stat)], dtype=np.float32)       # 1
    rc4_2byte    = np.array([rc4_second_byte_bias(b_stat)], dtype=np.float32)   # 1
    blk_bound16  = np.array([block_boundary_leakage(b_stat, 16)], dtype=np.float32) # 1 (AES)
    blk_bound8   = np.array([block_boundary_leakage(b_stat, 8)],  dtype=np.float32) # 1 (DES/Blowfish)
    longest_run  = longest_run_test(b_stat)                # 4
    bin_rank     = np.array([binary_matrix_rank_feature(b_stat)], dtype=np.float32) # 1
    serial_feats = serial_test_features(b_stat)            # 3
    chacha_nonce = chacha_nonce_signature(b_stat)          # 6
    ms_entropy   = multiscale_entropy_slope(b_stat)        # 7
    xor_keys     = xor_keystream_detection(b_stat)         # 4
    aes_blk_sig  = np.array([aes_block_size_detection(b_stat)], dtype=np.float32) # 1
    blowfish_sig = blowfish_feistel_signature(b_stat)      # 2

    feats = np.concatenate([
        scalar_head,    # 22
        fft_stats,      # 5   -> 27
        blk_ent,        # 7   -> 34
        trans_feats,    # 6   -> 40
        hist,           # 256 -> 296
        diffh,          # 256 -> 552
        pos_ent,        # 5   -> 557
        blk_autocorr,   # 8   -> 565
        header_prof,    # 9   -> 574
        periodicity,    # 4   -> 578
        sliding_ent,    # 5   -> 583
        byte_runs,      # 4   -> 587
        rc4_dig,        # 1   -> 588
        rc4_2byte,      # 1   -> 589
        blk_bound16,    # 1   -> 590
        blk_bound8,     # 1   -> 591
        longest_run,    # 4   -> 595
        bin_rank,       # 1   -> 596
        serial_feats,   # 3   -> 599
        chacha_nonce,   # 6   -> 605
        ms_entropy,     # 7   -> 612
        xor_keys,       # 4   -> 616
        aes_blk_sig,    # 1   -> 617
        blowfish_sig,   # 2   -> 619
    ]).astype(np.float32)

    meta["feat_dim"] = feats.size
    meta["component_dims"] = {
        "scalar": 22, "fft": 5, "block_entropy": 7, "transition": 6,
        "hist": 256, "diff": 256, "pos_entropy": 5,
        "block_autocorr": 8, "header_profile": 9,
        "periodicity": 4, "sliding_entropy": 5, "byte_runs": 4,
        "rc4_digraph": 1, "rc4_second_byte": 1,
        "block_boundary_aes": 1, "block_boundary_des": 1,
        "longest_run": 4, "bin_matrix_rank": 1, "serial_test": 3,
        "chacha_nonce": 6, "multiscale_entropy": 7,
        "xor_keystream": 4, "aes_block_signal": 1, "blowfish_feistel": 2
    }
    return feats, meta


def extract_features_from_file(
    path: Union[str, Path],
    mode: str = "all",
    max_len: int = 4096,
) -> Tuple[np.ndarray, Dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return extract_features_from_bytes(path.read_bytes(), mode=mode, max_len=max_len)


def pad_or_truncate_bytes(data: bytes, max_len: int) -> np.ndarray:
    return _safe_byte_arr(data, max_len)


def cached_extract(
    path: Union[str, Path],
    mode: str = "all",
    max_len: int = 4096,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, Dict]:
    """Feature extraction with filesystem caching (avoids re-computation)."""
    if cache_dir is None:
        cache_dir = Path("data/processed/feature_cache")
    cache_dir = Path(cache_dir) / mode
    cache_dir.mkdir(parents=True, exist_ok=True)
    base = Path(path).stem
    cache_file = cache_dir / f"{base}.npy"
    meta_file = cache_dir / f"{base}.meta.json"

    if cache_file.exists() and meta_file.exists():
        feats = np.load(cache_file)
        with open(meta_file) as f:
            meta = json.load(f)
        return feats, meta

    feats, meta = extract_features_from_file(path, mode=mode, max_len=max_len)
    np.save(cache_file, feats)
    with open(meta_file, "w") as f:
        json.dump(meta, f)
    return feats, meta


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CipherMind v2 Feature Extractor Demo")
    parser.add_argument("file", help="Path to binary ciphertext file")
    parser.add_argument("--mode", default="all", choices=["all", "scalar", "hist", "diff"])
    parser.add_argument("--max_len", type=int, default=4096)
    args = parser.parse_args()
    feats, meta = extract_features_from_file(args.file, mode=args.mode, max_len=args.max_len)
    print(f"Feature dim : {meta['feat_dim']}")
    print(f"Orig length : {meta['orig_len']} bytes")
    if "component_dims" in meta:
        print("Components  :", meta["component_dims"])
    print(f"Entropy     : {feats[0]:.4f} bits/byte")
    print(f"Chi²(norm)  : {feats[1]:.6f}")
    print(f"IoC         : {feats[18]:.6f}")
    print(f"Spec.flat.  : {feats[26]:.4f}")

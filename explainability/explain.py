"""
CipherMind v2 — Explainability Module
=======================================
Provides three complementary explainability methods:

1. Feature Importance via Permutation (model-agnostic)
   - Randomly permute each feature group, measure accuracy drop
   - Identifies which statistical descriptors matter most per cipher class

2. Attention Map Visualization
   - Extract cross-attention weights from CrossAttentionFusion
   - Shows which byte positions the model attends to per class
   - Key forensic insight: block boundaries, IV regions, padding

3. SHAP-style Gradient Attribution (GradientShap approximation)
   - Computes gradient × input for the statistical feature branch
   - No external SHAP dependency required

These outputs directly support journal figures and interpretability claims.

Usage:
    python explainability/explain.py --model model/ciphermind_v2_best.pt \
           --sample data/blobs/abc123.bin --algo AES
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feature_extractor import extract_features_from_bytes, FEATURE_DIM, raw_len
from src.hybrid_model import HierarchicalCipherNet


# ─────────────────────────────────────────────────────────────────────────────
# Feature group definitions (for permutation importance)
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_GROUPS = {
    "Shannon Entropy":       slice(0, 1),
    "Chi-Square":            slice(1, 2),
    "Basic Stats":           slice(2, 6),
    "Compression Proxy":     slice(6, 7),
    "Byte Ratios":           slice(7, 10),
    "Serial Correlation":    slice(10, 11),
    "Byte Range":            slice(11, 12),
    "Kurtosis/Skewness":     slice(12, 14),
    "Autocorrelations":      slice(14, 18),
    "Index of Coincidence":  slice(18, 19),
    "Bigram Entropy":        slice(19, 20),
    "Trigram Entropy":       slice(20, 21),
    "Run-Length Ratio":      slice(21, 22),
    "FFT Stats":             slice(22, 27),
    "Block Entropy Profile": slice(27, 34),
    "Transition Matrix":     slice(34, 40),
    "Byte Histogram (256d)": slice(40, 296),
    "Diff Histogram (256d)": slice(296, 552),
    "Positional Entropy":    slice(552, 557),
}

FEATURE_GROUP_NAMES = list(FEATURE_GROUPS.keys())


# ─────────────────────────────────────────────────────────────────────────────
# 1. Permutation Feature Importance
# ─────────────────────────────────────────────────────────────────────────────

def permutation_importance(
    model: HierarchicalCipherNet,
    bytes_batch: torch.Tensor,
    feats_batch: torch.Tensor,
    labels_batch: torch.Tensor,
    device: str = "cpu",
    n_repeats: int = 5,
) -> Dict[str, float]:
    """
    Compute feature group importance via permutation.
    
    Returns dict: group_name → mean accuracy drop when that group is permuted.
    Larger drop = more important feature group.
    """
    model.eval()
    bytes_batch = bytes_batch.to(device)
    feats_batch = feats_batch.to(device)
    labels_batch = labels_batch.to(device)

    # Baseline accuracy
    with torch.no_grad():
        out = model(bytes_batch, feats_batch)
        baseline_acc = (out["logits"].argmax(1) == labels_batch).float().mean().item()

    importances = {}
    for group_name, feat_slice in FEATURE_GROUPS.items():
        drops = []
        for _ in range(n_repeats):
            perturbed = feats_batch.clone()
            # Permute this group across the batch
            idx = torch.randperm(perturbed.shape[0])
            perturbed[:, feat_slice] = perturbed[idx][:, feat_slice]
            with torch.no_grad():
                out_perturbed = model(bytes_batch, perturbed)
                perturbed_acc = (
                    out_perturbed["logits"].argmax(1) == labels_batch
                ).float().mean().item()
            drops.append(baseline_acc - perturbed_acc)
        importances[group_name] = float(np.mean(drops))

    return importances, baseline_acc


def plot_feature_importance(importances: Dict[str, float], path: str,
                             title: str = "Feature Group Importance"):
    names = list(importances.keys())
    values = [importances[n] for n in names]
    sorted_pairs = sorted(zip(values, names), reverse=True)
    values_sorted = [v for v, _ in sorted_pairs]
    names_sorted = [n for _, n in sorted_pairs]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#e74c3c" if v > 0 else "#95a5a6" for v in values_sorted]
    bars = ax.barh(names_sorted, values_sorted, color=colors, edgecolor="white", height=0.7)
    ax.set_xlabel("Mean Accuracy Drop (higher = more important)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.grid(axis="x", alpha=0.3)
    # Annotate values
    for bar, val in zip(bars, values_sorted):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Feature importance plot saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Attention Visualization
# ─────────────────────────────────────────────────────────────────────────────

def extract_attention_maps(
    model: HierarchicalCipherNet,
    bytes_in: torch.Tensor,
    feats_in: torch.Tensor,
    device: str = "cpu",
) -> Dict:
    """
    Extract cross-attention weights from the CrossAttentionFusion module.
    
    Returns:
        attn_weights : (H, L') attention map (H = num heads, L' = seq length)
        predicted_class : int
        confidence : float
    """
    model.eval()
    with torch.no_grad():
        out = model(
            bytes_in.to(device),
            feats_in.to(device),
            return_embeddings=True
        )
    attn = out["attn"].squeeze(0).cpu().numpy()   # (H, L')
    probs = out["probs"].squeeze(0).cpu().numpy()
    pred_cls = int(probs.argmax())
    conf = float(probs.max())
    return {"attn": attn, "predicted_class": pred_cls, "confidence": conf, "probs": probs}


def plot_attention_maps(
    attn_weights: np.ndarray,
    raw_bytes: np.ndarray,
    class_name: str,
    path: str,
    raw_len: int = 4096,
):
    """
    Visualize attention weights over byte positions.
    
    Overlays:
    - Mean attention across heads
    - Per-head attention heatmap
    - Raw byte values for context
    """
    n_heads, seq_len = attn_weights.shape
    mean_attn = attn_weights.mean(axis=0)  # (L',)

    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(3, 1, height_ratios=[2, 1, 1], hspace=0.4)

    # Top: per-head heatmap
    ax0 = fig.add_subplot(gs[0])
    sns.heatmap(attn_weights, cmap="hot", ax=ax0,
                xticklabels=False, yticklabels=[f"H{i}" for i in range(n_heads)],
                cbar_kws={"shrink": 0.5})
    ax0.set_title(f"Cross-Attention Weights — {class_name} (all heads)", fontsize=12)
    ax0.set_xlabel("Byte Sequence Position (scaled)")
    ax0.set_ylabel("Attention Head")

    # Middle: mean attention
    ax1 = fig.add_subplot(gs[1])
    x = np.linspace(0, raw_len, len(mean_attn))
    ax1.fill_between(x, mean_attn, alpha=0.7, color="#e74c3c")
    ax1.plot(x, mean_attn, color="#c0392b", linewidth=1)
    ax1.set_ylabel("Mean Attention")
    ax1.set_xlabel("Byte Position")
    ax1.set_title("Mean Attention Across Heads")
    ax1.grid(True, alpha=0.3)

    # Bottom: raw byte values
    ax2 = fig.add_subplot(gs[2])
    raw_display = raw_bytes[:raw_len].astype(float)
    ax2.plot(raw_display, color="#3498db", linewidth=0.5, alpha=0.7)
    ax2.set_ylabel("Byte Value")
    ax2.set_xlabel("Byte Position")
    ax2.set_title("Raw Byte Values")
    ax2.grid(True, alpha=0.3)

    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Attention map saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Gradient Attribution (GradientShap approximation)
# ─────────────────────────────────────────────────────────────────────────────

def gradient_attribution(
    model: HierarchicalCipherNet,
    bytes_in: torch.Tensor,
    feats_in: torch.Tensor,
    target_class: int,
    device: str = "cpu",
    n_baseline_samples: int = 20,
) -> np.ndarray:
    """
    Integrated Gradients approximation for the statistical feature branch.
    
    Computes expected gradient × (input - baseline) over random baselines,
    attributing each of the 557 statistical features to the target class.
    
    Returns: attribution vector of shape (feat_dim,)
    """
    model.eval()
    bytes_in = bytes_in.to(device)
    feats_in = feats_in.to(device)
    feats_in.requires_grad_(True)

    attributions = torch.zeros_like(feats_in)
    for _ in range(n_baseline_samples):
        # Random baseline (standard normal)
        baseline = torch.randn_like(feats_in) * 0.1
        interpolated = baseline + (feats_in - baseline) * torch.rand(1).item()
        interpolated = interpolated.detach().requires_grad_(True)

        out = model(bytes_in, interpolated)
        score = out["logits"][0, target_class]
        score.backward()

        if interpolated.grad is not None:
            attributions += (interpolated.grad * (feats_in - baseline)).detach()

    attributions = (attributions / n_baseline_samples).squeeze(0).cpu().numpy()
    feats_in.requires_grad_(False)
    return attributions


def plot_gradient_attribution(
    attributions: np.ndarray,
    path: str,
    class_name: str,
    top_k: int = 20,
):
    """Bar plot of top-k most influential statistical features."""
    # Map individual feature indices to group names
    def get_group(idx):
        for name, slc in FEATURE_GROUPS.items():
            if slc.start <= idx < slc.stop:
                return name
        return f"feat_{idx}"

    # Aggregate attributions by group
    group_attrs = {name: 0.0 for name in FEATURE_GROUPS}
    for i, val in enumerate(attributions):
        g = get_group(i)
        if g in group_attrs:
            group_attrs[g] += abs(val)

    sorted_groups = sorted(group_attrs.items(), key=lambda x: x[1], reverse=True)
    names = [g for g, _ in sorted_groups[:top_k]]
    vals = [v for _, v in sorted_groups[:top_k]]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(vals)))[::-1]
    ax.barh(names, vals, color=colors, edgecolor="white")
    ax.set_xlabel("|Integrated Gradient Attribution|", fontsize=11)
    ax.set_title(f"Feature Attribution for class: {class_name}", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Attribution plot saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Comprehensive per-class analysis (generates all figures for paper)
# ─────────────────────────────────────────────────────────────────────────────

def generate_paper_figures(
    model: HierarchicalCipherNet,
    val_loader,
    classes: List[str],
    device: str,
    output_dir: str,
    n_batches: int = 10,
):
    """
    Generate all explainability figures needed for the paper:
    1. Global feature importance heatmap
    2. Per-class attention maps (one sample per class)
    3. Gradient attribution for each class
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating paper figures...")
    model.eval()

    # Accumulate a batch of all-class samples for importance
    all_bytes, all_feats, all_labels = [], [], []
    for i, (xb, xf, yb) in enumerate(val_loader):
        all_bytes.append(xb)
        all_feats.append(xf)
        all_labels.append(yb)
        if i >= n_batches:
            break
    all_bytes = torch.cat(all_bytes, dim=0)
    all_feats = torch.cat(all_feats, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    # 1. Global permutation importance
    print("Computing permutation importance...")
    importances, baseline_acc = permutation_importance(
        model, all_bytes, all_feats, all_labels, device=device
    )
    plot_feature_importance(
        importances,
        str(output_dir / "feature_importance_global.png"),
        title=f"Global Feature Group Importance (baseline acc={baseline_acc:.4f})"
    )
    with open(output_dir / "feature_importance.json", "w") as f:
        json.dump({"baseline_acc": baseline_acc, "importances": importances}, f, indent=2)

    # 2. Attention maps — one sample per class
    print("Generating attention maps per class...")
    seen_classes = set()
    for i in range(len(all_labels)):
        cls_idx = int(all_labels[i].item())
        if cls_idx in seen_classes:
            continue
        seen_classes.add(cls_idx)
        cls_name = classes[cls_idx]

        attn_info = extract_attention_maps(
            model,
            all_bytes[i:i+1],
            all_feats[i:i+1],
            device=device
        )
        raw_np = (all_bytes[i].cpu().numpy() * 255).astype(np.uint8)
        plot_attention_maps(
            attn_info["attn"],
            raw_np,
            cls_name,
            str(output_dir / f"attention_{cls_name}.png"),
        )

        if len(seen_classes) >= len(classes):
            break

    # 3. Gradient attribution per class
    print("Computing gradient attributions...")
    seen_classes2 = set()
    for i in range(len(all_labels)):
        cls_idx = int(all_labels[i].item())
        if cls_idx in seen_classes2:
            continue
        seen_classes2.add(cls_idx)
        cls_name = classes[cls_idx]

        attrs = gradient_attribution(
            model, all_bytes[i:i+1], all_feats[i:i+1],
            target_class=cls_idx, device=device
        )
        plot_gradient_attribution(
            attrs,
            str(output_dir / f"attribution_{cls_name}.png"),
            class_name=cls_name,
        )
        if len(seen_classes2) >= len(classes):
            break

    print(f"All paper figures saved to: {output_dir}")




# ─────────────────────────────────────────────────────────────────────────────
# 4. LIME-style Local Explanation (Issue #5 FIX)
# ─────────────────────────────────────────────────────────────────────────────

def lime_local_explanation(
    model: HierarchicalCipherNet,
    bytes_in: torch.Tensor,
    feats_in: torch.Tensor,
    target_class: int,
    device: str = "cpu",
    n_samples: int = 200,
    noise_std: float = 0.15,
) -> Dict[str, float]:
    """
    LIME-style local linear approximation of feature importance.

    Perturbs the statistical feature vector with Gaussian noise around
    the input, fits a weighted linear model on predictions, and uses
    coefficients as local importance scores.

    This gives per-sample explanations unlike global permutation importance,
    satisfying the "local fidelity" criterion required for research-grade XAI.

    Returns
    -------
    dict: feature_group_name → local importance coefficient
    """
    model.eval()
    bytes_in = bytes_in.to(device)
    feats_np = feats_in.cpu().numpy().squeeze(0)

    # Generate perturbed samples around the input
    perturbed_feats = []
    for _ in range(n_samples):
        noise = np.random.normal(0, noise_std, size=feats_np.shape).astype(np.float32)
        perturbed_feats.append(feats_np + noise)
    perturbed_arr = np.stack(perturbed_feats)   # (N, F)

    # Get model predictions for all perturbations
    preds = []
    batch_size = 32
    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            batch_f = torch.from_numpy(perturbed_arr[start:start+batch_size]).to(device)
            batch_b = bytes_in.expand(batch_f.shape[0], -1)
            out = model(batch_b, batch_f)
            prob = out["probs"][:, target_class].cpu().numpy()
            preds.extend(prob.tolist())
    preds = np.array(preds)

    # Proximity weights: samples close to original get higher weight
    distances = np.linalg.norm(perturbed_arr - feats_np, axis=1)
    kernel_width = np.percentile(distances, 75) + 1e-9
    weights = np.exp(-(distances / kernel_width) ** 2)

    # Fit weighted linear model per feature group
    group_importances = {}
    for group_name, feat_slice in FEATURE_GROUPS.items():
        group_feat = perturbed_arr[:, feat_slice]
        # Weighted least squares: minimize sum_i w_i (pred_i - X_i @ beta)^2
        X = group_feat - feats_np[feat_slice]  # centered perturbation
        W = np.diag(weights)
        XtW = X.T @ W
        try:
            beta = np.linalg.lstsq(XtW @ X, XtW @ preds, rcond=None)[0]
            importance = float(np.abs(beta).mean())
        except Exception:
            importance = 0.0
        group_importances[group_name] = importance

    return group_importances


# ─────────────────────────────────────────────────────────────────────────────
# 5. Interpretability Evaluation Metrics (Issue #5 FIX)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_interpretability(
    perm_importances: Dict[str, float],
    lime_importances: Dict[str, float],
    grad_attributions: np.ndarray,
    output_path: str,
) -> Dict[str, float]:
    """
    Compute interpretability evaluation metrics for the paper:

    1. Rank Correlation (Spearman) between permutation and LIME rankings
       → High correlation = both methods agree = stable explanation
    2. Top-K Consistency: fraction of top-5 groups that agree across methods
    3. Explanation Sparsity: fraction of groups with |importance| > threshold
       → Sparse = focused, interpretable explanation
    4. Attribution Concentration: what % of total attribution is in top-3 groups

    These metrics directly address the reviewer concern about "shallow explainability".
    """
    from scipy.stats import spearmanr

    groups = list(perm_importances.keys())
    perm_vals = np.array([perm_importances[g] for g in groups])
    lime_vals = np.array([lime_importances.get(g, 0.0) for g in groups])

    # 1. Spearman rank correlation
    rho, p_val = spearmanr(perm_vals, lime_vals)

    # 2. Top-K consistency
    k = 5
    top_perm = set(np.argsort(perm_vals)[::-1][:k])
    top_lime = set(np.argsort(lime_vals)[::-1][:k])
    topk_consistency = len(top_perm & top_lime) / k

    # 3. Explanation sparsity (fraction of groups with importance > mean)
    threshold = perm_vals.mean()
    sparsity = float(np.sum(perm_vals > threshold) / len(perm_vals))

    # 4. Attribution concentration (top-3 groups hold what fraction of total)
    if grad_attributions is not None:
        group_grad = {}
        for name, slc in FEATURE_GROUPS.items():
            group_grad[name] = float(np.abs(grad_attributions[slc]).sum())
        total = sum(group_grad.values()) + 1e-9
        sorted_grad = sorted(group_grad.values(), reverse=True)
        concentration = sum(sorted_grad[:3]) / total
    else:
        concentration = float("nan")

    metrics = {
        "spearman_rho_perm_lime": float(rho),
        "spearman_p_value":       float(p_val),
        "topk_consistency":       topk_consistency,
        "explanation_sparsity":   sparsity,
        "attribution_concentration_top3": concentration,
    }

    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nInterpretability Metrics:")
    for k_name, v in metrics.items():
        print(f"  {k_name:<45}: {v:.4f}")

    return metrics


def plot_lime_vs_permutation(
    perm_importances: Dict[str, float],
    lime_importances: Dict[str, float],
    path: str,
    class_name: str = "",
):
    """Side-by-side comparison of LIME and permutation importance."""
    groups = list(perm_importances.keys())
    perm_vals = [perm_importances[g] for g in groups]
    lime_vals = [lime_importances.get(g, 0.0) for g in groups]

    # Sort by permutation importance
    order = np.argsort(perm_vals)[::-1]
    groups_s  = [groups[i] for i in order]
    perm_s    = [perm_vals[i] for i in order]
    lime_s    = [lime_vals[i] for i in order]

    x = np.arange(len(groups_s))
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.barh(x + width/2, perm_s, width, label="Permutation Importance",
            color="#e74c3c", alpha=0.85)
    ax.barh(x - width/2, lime_s, width, label="LIME Local Importance",
            color="#3498db", alpha=0.85)
    ax.set_yticks(x)
    ax.set_yticklabels(groups_s, fontsize=9)
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title(f"Permutation vs LIME Importance — {class_name}", fontsize=12,
                 fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"LIME vs Permutation plot saved: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CipherMind v2 Explainability")
    parser.add_argument("--model",     required=True, help="Path to saved model .pt")
    parser.add_argument("--sample",    required=True, help="Path to binary sample file")
    parser.add_argument("--algo",      default="Unknown")
    parser.add_argument("--labels",    default="model/label_map.json")
    parser.add_argument("--out_dir",   default="explainability/outputs")
    parser.add_argument("--raw_len",   type=int, default=4096)
    args = parser.parse_args()

    ROOT = Path(__file__).resolve().parents[1]
    with open(ROOT / args.labels) as f:
        label_map = json.load(f)
    classes = list(label_map.keys())
    num_classes = len(classes)

    # Detect feat dim
    sample_bytes = Path(args.sample).read_bytes()
    feats, meta = extract_features_from_bytes(sample_bytes, mode="all", max_len=args.raw_len)
    feat_dim = feats.shape[0]

    device = "cpu"
    model = HierarchicalCipherNet(
    all_classes=classes,
    feat_dim=feat_dim,
    raw_len=raw_len
)
    ckpt = torch.load(args.model, map_location="cpu")
    model.load_state_dict(ckpt.get("model_state", ckpt))
    model.eval()

    # Raw bytes array
    raw_arr = np.frombuffer(sample_bytes, dtype=np.uint8).astype(np.float32)
    raw_arr = raw_arr[:args.raw_len] if raw_arr.size >= args.raw_len else \
              np.pad(raw_arr, (0, args.raw_len - raw_arr.size))
    raw_arr /= 255.0

    xb = torch.from_numpy(raw_arr).unsqueeze(0)
    xf = torch.from_numpy(feats).unsqueeze(0)

    # Predict
    attn_info = extract_attention_maps(model, xb, xf)
    pred_class = classes[attn_info["predicted_class"]]
    conf = attn_info["confidence"]
    print(f"Predicted: {pred_class} (conf={conf:.4f})")
    print(f"True label: {args.algo}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes_display = (xb.squeeze(0).numpy() * 255).astype(np.uint8)
    plot_attention_maps(
        attn_info["attn"], raw_bytes_display, pred_class,
        str(out_dir / f"attention_{pred_class}.png")
    )

    attrs = gradient_attribution(model, xb, xf, target_class=attn_info["predicted_class"])
    plot_gradient_attribution(attrs, str(out_dir / f"attribution_{pred_class}.png"),
                              class_name=pred_class)
    print("Done.")

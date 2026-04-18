"""
CipherMind v2 — Production Inference
======================================
Unified prediction script for:
  - Single file or raw ciphertext string
  - Batch prediction from a directory or CSV
  - Open-set detection (unknown cipher families)
  - JSON-structured output for downstream pipelines

Usage:
    # Single sample
    python scripts/predict_v2.py --input path/to/ciphertext.bin

    # Raw string
    python scripts/predict_v2.py --text "KHOOR ZRUOG"

    # Batch
    python scripts/predict_v2.py --batch path/to/dir/ --output results.json

    # With open-set threshold
    python scripts/predict_v2.py --input file.bin --threshold 0.70
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.feature_extractor import extract_features_from_bytes
from src.hybrid_model import HierarchicalCipherNet


def get_device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_and_classes(model_path: str, labels_path: str, raw_len: int, feat_dim: int):
    """Load model and class labels from checkpoint."""
    with open(labels_path) as f:
        label_map = json.load(f)
    classes = list(label_map.keys())
    num_classes = len(classes)

    model = HierarchicalCipherNet(
        raw_len=raw_len, feat_dim=feat_dim, num_classes=num_classes
    )
    ckpt = torch.load(model_path, map_location="cpu")
    state_dict = ckpt.get("model_state", ckpt)
    # Handle wrapped state dicts
    if not any(k.startswith("byte_cnn") for k in state_dict.keys()):
        state_dict = {f"module.{k}": v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model, classes


def bytes_to_input(data: bytes, raw_len: int):
    """Convert raw bytes to model input tensors."""
    arr = np.frombuffer(data, dtype=np.uint8).astype(np.float32)
    arr = arr[:raw_len] if arr.size >= raw_len else \
          np.pad(arr, (0, raw_len - arr.size))
    arr /= 255.0
    feats, _ = extract_features_from_bytes(data, mode="all", max_len=raw_len)
    xb = torch.from_numpy(arr).unsqueeze(0)
    xf = torch.from_numpy(feats).unsqueeze(0)
    return xb, xf


def predict_single(
    model: HierarchicalCipherNet,
    data: bytes,
    classes: list,
    device,
    raw_len: int = 4096,
    threshold: float = 0.65,
) -> dict:
    """Run inference on a single ciphertext."""
    xb, xf = bytes_to_input(data, raw_len)
    model.eval()
    with torch.no_grad():
        out = model(xb.to(device), xf.to(device), return_embeddings=False)

    probs = out["probs"].squeeze(0).cpu().numpy()
    proto_sim = out["proto_sim"].squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    confidence = float(probs.max())
    top3 = [(classes[i], float(probs[i])) for i in probs.argsort()[::-1][:3]]
    proto_nearest_idx = int(proto_sim.argmax())

    # Open-set detection
    is_unknown = confidence < threshold
    predicted = "UNKNOWN_CIPHER" if is_unknown else classes[pred_idx]

    return {
        "predicted_class": predicted,
        "is_unknown": is_unknown,
        "confidence": round(confidence, 6),
        "top3_predictions": [(cls, round(p, 6)) for cls, p in top3],
        "nearest_known_class": classes[proto_nearest_idx],
        "proto_similarity": round(float(proto_sim.max()), 6),
        "input_size_bytes": len(data),
        "entropy_hint": float(feats_hint(data)),
    }


def feats_hint(data: bytes) -> float:
    """Quick entropy hint for display."""
    if not data:
        return 0.0
    arr = np.frombuffer(data[:4096], dtype=np.uint8)
    counts = np.bincount(arr, minlength=256).astype(float)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def main():
    parser = argparse.ArgumentParser(description="CipherMind v2 Prediction")
    parser.add_argument("--input",     default=None, help="Path to binary file")
    parser.add_argument("--text",      default=None, help="Raw ciphertext string")
    parser.add_argument("--batch",     default=None, help="Directory of .bin files")
    parser.add_argument("--output",    default=None, help="JSON output file for batch mode")
    parser.add_argument("--model",     default="model/ciphermind_v2_best.pt")
    parser.add_argument("--labels",    default="model/label_map.json")
    parser.add_argument("--raw_len",   type=int, default=4096)
    parser.add_argument("--threshold", type=float, default=0.65,
                        help="Confidence threshold below which sample is 'UNKNOWN'")
    args = parser.parse_args()

    ROOT = Path(__file__).resolve().parents[1]
    device = get_device()
    print(f"Using device: {device}")

    # Determine feat_dim from a quick probe
    if args.input:
        probe_data = Path(args.input).read_bytes()
    elif args.text:
        probe_data = args.text.encode("utf-8")
    elif args.batch:
        probe_data = next(Path(args.batch).glob("*.bin")).read_bytes()
    else:
        parser.print_help()
        sys.exit(1)

    probe_feats, meta = extract_features_from_bytes(probe_data, mode="all", max_len=args.raw_len)
    feat_dim = len(probe_feats)
    print(f"Feature dim: {feat_dim}")

    model, classes = load_model_and_classes(
        str(ROOT / args.model),
        str(ROOT / args.labels),
        args.raw_len,
        feat_dim,
    )
    model = model.to(device)
    print(f"Model loaded. Classes ({len(classes)}): {classes}")

    # ── Single prediction ────────────────────────────────────────────────────
    if args.input or args.text:
        data = (Path(args.input).read_bytes() if args.input
                else args.text.encode("utf-8"))
        result = predict_single(model, data, classes, device, args.raw_len, args.threshold)
        print("\n" + "="*55)
        print("  CipherMind v2 — Prediction Result")
        print("="*55)
        print(f"  Predicted Class  : {result['predicted_class']}")
        print(f"  Confidence       : {result['confidence']:.4f}")
        print(f"  Is Unknown?      : {result['is_unknown']}")
        print(f"  Nearest Known    : {result['nearest_known_class']}")
        print(f"  Shannon Entropy  : {result['entropy_hint']:.4f} bits/byte")
        print(f"\n  Top-3 Predictions:")
        for cls, prob in result["top3_predictions"]:
            bar = "█" * int(prob * 30)
            print(f"    {cls:<18} {prob:.4f}  {bar}")
        print("="*55)

        if args.output:
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2)
            print(f"Result saved to: {args.output}")
        return

    # ── Batch prediction ─────────────────────────────────────────────────────
    if args.batch:
        batch_dir = Path(args.batch)
        files = list(batch_dir.glob("*.bin"))
        print(f"Batch prediction: {len(files)} files in {batch_dir}")

        results = []
        for fpath in sorted(files):
            data = fpath.read_bytes()
            r = predict_single(model, data, classes, device, args.raw_len, args.threshold)
            r["file"] = fpath.name
            results.append(r)
            status = "?" if r["is_unknown"] else r["predicted_class"]
            print(f"  {fpath.name:<30} → {status:<20} conf={r['confidence']:.3f}")

        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\nBatch results saved to: {args.output}")

        # Summary
        from collections import Counter
        pred_counts = Counter(r["predicted_class"] for r in results)
        n_unknown = sum(1 for r in results if r["is_unknown"])
        print(f"\nBatch summary: {len(results)} files, {n_unknown} unknown")
        for cls, cnt in pred_counts.most_common():
            print(f"  {cls:<22} {cnt:5d} samples")


if __name__ == "__main__":
    main()

#!/bin/bash
# CipherMind v2 — Production Training Script
# Target: 90%+ accuracy for journal publication
# All stability fixes applied

set -e

echo "==================================================================="
echo " CipherMind v2 — Production Training"
echo " Target: 90%+ accuracy (journal-quality)"
echo "==================================================================="
echo ""

# Step 1: Clean old caches
echo "[1/4] Cleaning old feature caches..."
rm -f data/processed/features_len4096.npy
rm -rf data/blobs/*
mkdir -p data/blobs

# Step 2: Generate dataset
echo "[2/4] Generating 30K dataset with 602-d features..."
python generate_dataset.py \
    --n_per_class 1500 \
    --out_dir data/ \
    --seed 42

# Verify feature dimension
FEAT_DIM=$(python -c "from src.feature_extractor import FEATURE_DIM; print(FEATURE_DIM)")
if [ "$FEAT_DIM" != "602" ]; then
    echo "ERROR: Feature dim is $FEAT_DIM, expected 602"
    exit 1
fi
echo "✓ Feature dimension verified: 602"

# Step 3: Baseline training (no AMP, verify stability)
echo "[3/4] Running baseline training (60 epochs, no AMP)..."
python scripts/train_v2.py \
    --epochs 60 \
    --batch 64 \
    --lr 2e-4 \
    --warmup 10 \
    --augment \
    --balanced \
    --patience 20 \
    --seed 42 \
    --save_dir model/

# Step 4: Full 5-fold CV with AMP (production run)
echo "[4/4] Full 5-fold CV training (150 epochs, AMP enabled)..."
python scripts/train_v2.py \
    --kfold \
    --folds 5 \
    --epochs 150 \
    --batch 64 \
    --lr 2e-4 \
    --warmup 10 \
    --augment \
    --balanced \
    --amp \
    --patience 25 \
    --seed 42 \
    --save_dir model/

echo ""
echo "==================================================================="
echo " Training Complete!"
echo " Check reports/kfold_results.csv for metrics"
echo " Target metrics:"
echo "   - Overall accuracy: >90%"
echo "   - Stage 1 accuracy: >95%"
echo "   - ChaCha20 F1: >0.75"
echo "   - RC4 F1: >0.75"
echo "   - Gzip_AES F1: >0.70"
echo "   - All classes F1 > 0.60"
echo "==================================================================="

#!/usr/bin/env python3
"""
Generate test predictions using SigLIP fusion with best hyperparameters.
Output format: sample_id, price
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
import argparse

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.models.knn_regressor import KNNRegressor


def main():
    parser = argparse.ArgumentParser(description="Generate test predictions (SigLIP v3)")
    parser.add_argument('--k', type=int, required=True, help='Number of neighbors (from hyperparameter search)')
    parser.add_argument('--alpha', type=float, required=True, help='Temperature parameter (from hyperparameter search)')
    parser.add_argument('--output', type=str, default='experiments/results/final_submission_siglip.csv', help='Output CSV path')
    args = parser.parse_args()
    
    print("=" * 80)
    print("TEST PREDICTION (SIGLIP FUSION v3)")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print(f"Hyperparameters:")
    print(f"  k: {args.k}")
    print(f"  alpha: {args.alpha}")
    print()
    
    # Paths
    train_data_path = PROJECT_ROOT / "../DATA/Processed_data/train_v2.csv"
    test_data_path = PROJECT_ROOT / "../DATA/Processed_data/test_v2.csv"
    train_fused_path = PROJECT_ROOT / "artifacts/embeddings/fused/train_fused_embeddings_siglip.npy"
    test_fused_path = PROJECT_ROOT / "artifacts/embeddings/fused/test_fused_embeddings_siglip.npy"
    train_index_path = PROJECT_ROOT / "artifacts/faiss/siglip/train_index_full_siglip.faiss"
    output_dir = PROJECT_ROOT / args.output
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv(train_data_path)
    test_df = pd.read_csv(test_data_path)
    train_prices = train_df['price'].values
    print(f"✓ Train: {len(train_df):,} samples")
    print(f"✓ Test: {len(test_df):,} samples")
    
    # Load embeddings
    print("\nLoading SigLIP fusion embeddings...")
    train_fused = np.load(train_fused_path)
    test_fused = np.load(test_fused_path)
    print(f"✓ Train embeddings: {train_fused.shape}")
    print(f"✓ Test embeddings: {test_fused.shape}")
    
    # Create KNN regressor
    print(f"\nInitializing KNN regressor (k={args.k}, alpha={args.alpha})...")
    knn = KNNRegressor(
        k=args.k,
        alpha=args.alpha,
        use_log_space=True,
    )
    
    # Fit on full train data
    print("Fitting KNN on full train index...")
    knn.fit(train_index_path, train_prices)
    print("✓ Fitted")
    
    # Predict test
    print(f"\nPredicting {len(test_df):,} test samples...")
    test_predictions = knn.predict(test_fused)
    print("✓ Predictions generated")
    
    # Verify predictions
    print("\nValidating predictions...")
    n_positive = (test_predictions > 0).sum()
    n_negative = (test_predictions <= 0).sum()
    n_nan = np.isnan(test_predictions).sum()
    n_inf = np.isinf(test_predictions).sum()
    
    print(f"  Positive: {n_positive:,}")
    print(f"  Negative: {n_negative:,}")
    print(f"  NaN: {n_nan:,}")
    print(f"  Inf: {n_inf:,}")
    print(f"  Min: ${test_predictions.min():.2f}")
    print(f"  Max: ${test_predictions.max():.2f}")
    print(f"  Mean: ${test_predictions.mean():.2f}")
    print(f"  Median: ${np.median(test_predictions):.2f}")
    
    if n_negative > 0 or n_nan > 0 or n_inf > 0:
        print("\n⚠ WARNING: Found invalid predictions! Clipping to positive values...")
        test_predictions = np.clip(test_predictions, 0.01, None)
        test_predictions = np.nan_to_num(test_predictions, nan=1.0)
    
    # Create submission dataframe
    print("\nCreating submission file...")
    submission_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': test_predictions
    })
    
    # Verify format
    print("\nVerifying submission format...")
    print(f"  Rows: {len(submission_df):,}")
    print(f"  Columns: {list(submission_df.columns)}")
    print(f"  Sample rows:")
    print(submission_df.head(3).to_string(index=False))
    
    # Check for required columns
    assert 'sample_id' in submission_df.columns, "Missing 'sample_id' column"
    assert 'price' in submission_df.columns, "Missing 'price' column"
    assert len(submission_df) == len(test_df), f"Row count mismatch: {len(submission_df)} vs {len(test_df)}"
    print("✓ Format validated")
    
    # Save submission
    submission_df.to_csv(output_dir, index=False)
    print(f"\n✓ Saved submission: {output_dir}")
    print(f"  Size: {output_dir.stat().st_size / 1024:.1f} KB")
    
    print("\n" + "=" * 80)
    print("✓ Test prediction completed!")
    print(f"Finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    print(f"\nSubmission file ready: {output_dir}")
    print(f"This file contains {len(submission_df):,} predictions for test samples.")


if __name__ == '__main__':
    main()


"""
Generate final test predictions using full train index.
Uses best hyperparameters from tuning or specified defaults.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
import argparse
import json

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.models.knn_regressor import KNNRegressor


def main():
    parser = argparse.ArgumentParser(description="Generate test predictions")
    parser.add_argument('--k', type=int, default=None, help='Number of neighbors (None = use best from tuning)')
    parser.add_argument('--alpha', type=float, default=None, help='Temperature parameter (None = use best from tuning)')
    parser.add_argument('--output', type=str, default='test_predictions.csv', help='Output filename')
    args = parser.parse_args()
    
    print("=" * 80)
    print("TEST PREDICTION")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Paths
    train_data_path = PROJECT_ROOT / "../DATA/Processed_data/train_v2.csv"
    test_data_path = PROJECT_ROOT / "../DATA/Processed_data/test_v2.csv"
    train_fused_path = PROJECT_ROOT / "artifacts/embeddings/fused/train_fused_embeddings.npy"
    test_fused_path = PROJECT_ROOT / "artifacts/embeddings/fused/test_fused_embeddings.npy"
    full_index_path = PROJECT_ROOT / "artifacts/faiss/baseline/train_index_full.faiss"
    best_params_path = PROJECT_ROOT / "experiments/results/best_hyperparameters.json"
    output_dir = PROJECT_ROOT / "experiments/results"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load best hyperparameters if not specified
    if args.k is None or args.alpha is None:
        print("Loading best hyperparameters from tuning...")
        if best_params_path.exists():
            with open(best_params_path) as f:
                best_params = json.load(f)
            k = args.k if args.k is not None else best_params['k']
            alpha = args.alpha if args.alpha is not None else best_params['alpha']
            print(f"✓ Loaded best params: k={k}, alpha={alpha}, smape={best_params.get('smape', 'N/A')}")
        else:
            print("⚠️  No best hyperparameters found, using defaults")
            k = args.k if args.k is not None else 50
            alpha = args.alpha if args.alpha is not None else 5.0
    else:
        k = args.k
        alpha = args.alpha
    
    print(f"\nHyperparameters:")
    print(f"  k: {k}")
    print(f"  alpha: {alpha}")
    print()
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv(train_data_path)
    test_df = pd.read_csv(test_data_path)
    train_prices = train_df['price'].values
    test_sample_ids = test_df['sample_id'].values
    print(f"✓ Train: {len(train_df):,} samples")
    print(f"✓ Test: {len(test_df):,} samples")
    
    # Load embeddings
    print("\nLoading embeddings...")
    train_fused = np.load(train_fused_path)
    test_fused = np.load(test_fused_path)
    print(f"✓ Train embeddings: {train_fused.shape}")
    print(f"✓ Test embeddings: {test_fused.shape}")
    print()
    
    # Create regressor
    print("Creating regressor...")
    regressor = KNNRegressor(k=k, alpha=alpha, use_log_space=True)
    regressor.fit(full_index_path, train_prices)
    print()
    
    # Predict test prices
    print("Predicting test prices...")
    test_predictions = regressor.predict(test_fused)
    print(f"✓ Generated {len(test_predictions):,} predictions")
    print()
    
    # Statistics
    print("Prediction Statistics:")
    print(f"  Min: ${test_predictions.min():.2f}")
    print(f"  Max: ${test_predictions.max():.2f}")
    print(f"  Mean: ${test_predictions.mean():.2f}")
    print(f"  Median: ${np.median(test_predictions):.2f}")
    print(f"  Std: ${test_predictions.std():.2f}")
    print()
    
    # Check for invalid predictions
    n_negative = (test_predictions < 0).sum()
    n_zero = (test_predictions == 0).sum()
    n_very_high = (test_predictions > 1000).sum()
    
    if n_negative > 0:
        print(f"⚠️  Warning: {n_negative} negative predictions (clipping to 0.01)")
        test_predictions = np.maximum(test_predictions, 0.01)
    
    if n_zero > 0:
        print(f"⚠️  Warning: {n_zero} zero predictions (setting to 0.01)")
        test_predictions[test_predictions == 0] = 0.01
    
    if n_very_high > 0:
        print(f"⚠️  Note: {n_very_high} predictions > $1000 (may be outliers)")
    print()
    
    # Create submission DataFrame
    submission_df = pd.DataFrame({
        'sample_id': test_sample_ids,
        'price': test_predictions,
    })
    
    # Save predictions
    output_path = output_dir / args.output
    submission_df.to_csv(output_path, index=False)
    print(f"✓ Saved predictions to {output_path}")
    print(f"  Format: sample_id, price")
    print(f"  Rows: {len(submission_df):,}")
    print()
    
    # Show sample predictions
    print("Sample Predictions (first 10):")
    print(submission_df.head(10).to_string(index=False))
    print()
    
    # Summary
    print("=" * 80)
    print("PREDICTION COMPLETE")
    print("=" * 80)
    print(f"Hyperparameters: k={k}, alpha={alpha}")
    print(f"Predictions: {len(test_predictions):,}")
    print(f"Output: {output_path}")
    print(f"\n✅ Ready for submission!")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()


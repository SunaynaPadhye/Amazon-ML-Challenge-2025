"""
Out-of-Fold (OOF) validation for KNN price prediction.
Evaluates model on validation folds to estimate performance.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
import argparse

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.models.knn_regressor import KNNRegressor
from src.evaluation.metrics import compute_fold_metrics, compute_oof_smape, print_metrics_summary


def main():
    parser = argparse.ArgumentParser(description="Out-of-fold validation")
    parser.add_argument('--k', type=int, default=50, help='Number of neighbors')
    parser.add_argument('--alpha', type=float, default=5.0, help='Temperature parameter')
    parser.add_argument('--log-space', action='store_true', default=True, help='Use log-space predictions')
    args = parser.parse_args()
    
    print("=" * 80)
    print("OUT-OF-FOLD VALIDATION")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print(f"Hyperparameters:")
    print(f"  k: {args.k}")
    print(f"  alpha: {args.alpha}")
    print(f"  log_space: {args.log_space}")
    print()
    
    # Paths
    data_path = PROJECT_ROOT / "../DATA/Processed_data/train_v2.csv"
    fused_emb_path = PROJECT_ROOT / "artifacts/embeddings/fused/train_fused_embeddings.npy"
    splits_path = PROJECT_ROOT / "artifacts/splits/groupkfold_splits.parquet"
    index_dir = PROJECT_ROOT / "artifacts/faiss/cv_folds"
    output_dir = PROJECT_ROOT / "experiments/results"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv(data_path)
    train_prices = train_df['price'].values
    print(f"✓ Loaded {len(train_df):,} train samples")
    
    # Load fused embeddings
    print("Loading fused embeddings...")
    train_fused = np.load(fused_emb_path)
    print(f"✓ Loaded embeddings: {train_fused.shape}")
    
    # Load CV splits
    print("Loading CV splits...")
    splits_df = pd.read_parquet(splits_path)
    fold_assignments = splits_df['fold'].values
    n_folds = splits_df['fold'].nunique()
    print(f"✓ Loaded {n_folds}-fold splits")
    print()
    
    # OOF predictions
    oof_predictions = np.zeros(len(train_df), dtype=np.float32)
    
    # Predict each fold
    print("=" * 80)
    print("FOLD-WISE PREDICTIONS")
    print("=" * 80)
    
    y_true_per_fold = {}
    y_pred_per_fold = {}
    
    for fold in range(n_folds):
        print(f"\n--- Fold {fold} ---")
        
        # Get fold masks
        val_mask = fold_assignments == fold
        train_mask = ~val_mask
        
        n_train = train_mask.sum()
        n_val = val_mask.sum()
        
        print(f"Train: {n_train:,} samples")
        print(f"Val: {n_val:,} samples")
        
        # Get validation embeddings
        val_embeddings = train_fused[val_mask]
        val_prices_true = train_prices[val_mask]
        
        # Get train prices (for this fold's index)
        train_prices_fold = train_prices[train_mask]
        
        # Load fold index
        index_path = index_dir / f"fold_{fold}_train.faiss"
        print(f"Loading index: {index_path.name}")
        
        # Create regressor
        regressor = KNNRegressor(k=args.k, alpha=args.alpha, use_log_space=args.log_space)
        regressor.fit(index_path, train_prices_fold)
        
        # Predict
        print(f"Predicting {n_val:,} validation samples...")
        val_predictions = regressor.predict(val_embeddings)
        
        # Store predictions
        oof_predictions[val_mask] = val_predictions
        y_true_per_fold[fold] = val_prices_true
        y_pred_per_fold[fold] = val_predictions
        
        # Compute fold SMAPE
        from src.evaluation.metrics import smape
        fold_smape = smape(val_prices_true, val_predictions)
        print(f"✓ Fold {fold} SMAPE: {fold_smape:.4f}")
    
    print()
    
    # Compute overall metrics
    print("=" * 80)
    print("OVERALL METRICS")
    print("=" * 80)
    
    metrics_df = compute_fold_metrics(y_true_per_fold, y_pred_per_fold)
    print_metrics_summary(metrics_df, "Out-of-Fold Validation Results")
    
    # Save results
    results_path = output_dir / f"oof_results_k{args.k}_alpha{args.alpha}.csv"
    metrics_df.to_csv(results_path, index=False)
    print(f"✓ Saved results to {results_path}")
    
    # Save OOF predictions
    oof_path = output_dir / f"oof_predictions_k{args.k}_alpha{args.alpha}.parquet"
    oof_df = pd.DataFrame({
        'sample_id': train_df['sample_id'].values,
        'price_true': train_prices,
        'price_pred': oof_predictions,
        'fold': fold_assignments,
    })
    oof_df.to_parquet(oof_path, index=False)
    print(f"✓ Saved OOF predictions to {oof_path}")
    
    # Summary
    oof_smape_value = metrics_df[metrics_df['fold'] == 'mean']['smape'].values[0]
    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Out-of-Fold SMAPE: {oof_smape_value:.4f}")
    print(f"Hyperparameters: k={args.k}, alpha={args.alpha}")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()


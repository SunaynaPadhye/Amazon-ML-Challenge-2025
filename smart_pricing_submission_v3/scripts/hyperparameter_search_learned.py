"""
Hyperparameter grid search for KNN with learned fusion embeddings.
Searches over k (number of neighbors) and alpha (softmax temperature).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import product
from datetime import datetime
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.models.knn_regressor import KNNRegressor
from src.evaluation.metrics import smape


def evaluate_config(k, alpha, train_fused, train_prices, train_log_prices, splits_df, index_dir):
    """
    Evaluate a single hyperparameter configuration.
    
    Returns:
        dict with mean_smape and per-fold results
    """
    fold_assignments = splits_df['fold'].values
    n_folds = splits_df['fold'].nunique()
    
    fold_smapes = []
    
    for fold in range(n_folds):
        # Get fold masks
        val_mask = fold_assignments == fold
        
        # Get validation data
        val_embeddings = train_fused[val_mask]
        val_prices_true = train_prices[val_mask]
        
        # Get train prices (log space)
        train_prices_fold = train_log_prices[~val_mask]
        
        # Load fold index
        index_path = index_dir / f"fold_{fold}_train.faiss"
        
        # Create and fit regressor
        regressor = KNNRegressor(k=k, alpha=alpha)
        regressor.fit(index_path, train_prices_fold)
        
        # Predict (returns log predictions, need to convert back)
        val_predictions_log = regressor.predict(val_embeddings)
        val_predictions = np.expm1(val_predictions_log)
        
        # Compute SMAPE
        fold_smape = smape(val_prices_true, val_predictions)
        fold_smapes.append(fold_smape)
    
    # Return results
    return {
        'mean': np.mean(fold_smapes),
        'std': np.std(fold_smapes),
        'folds': fold_smapes,
    }


def main():
    print("=" * 80)
    print("HYPERPARAMETER GRID SEARCH - LEARNED FUSION")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Paths
    train_csv_path = PROJECT_ROOT / "../DATA/Processed_data/train_v2.csv"
    fused_emb_path = PROJECT_ROOT / "artifacts/embeddings/fused/train_fused_embeddings_learned.npy"
    splits_path = PROJECT_ROOT / "artifacts/splits/groupkfold_splits.parquet"
    index_dir = PROJECT_ROOT / "artifacts/faiss/cv_folds_learned"
    results_dir = PROJECT_ROOT / "experiments/results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv(train_csv_path)
    train_prices = train_df['price'].values
    train_log_prices = np.log1p(train_prices)
    train_fused = np.load(fused_emb_path)
    splits_df = pd.read_parquet(splits_path)
    print(f"✓ Loaded {len(train_df):,} samples\n")
    
    # Hyperparameter grid (COARSE - for quick analysis)
    k_values = [10, 20, 30]
    alpha_values = [10, 20, 30]
    
    print(f"Grid Search Configuration (COARSE):")
    print(f"  k values: {k_values}")
    print(f"  alpha values: {alpha_values}")
    print(f"  Total combinations: {len(k_values) * len(alpha_values)}")
    print(f"  NOTE: This is a coarse grid for quick analysis")
    print()
    
    # Grid search
    print("=" * 80)
    print("GRID SEARCH")
    print("=" * 80)
    print()
    
    results = []
    best_smape = float('inf')
    best_params = None
    
    configs = list(product(k_values, alpha_values))
    
    for k, alpha in tqdm(configs, desc="Grid Search"):
        print(f"\nEvaluating k={k}, alpha={alpha}...")
        
        eval_results = evaluate_config(
            k=k,
            alpha=alpha,
            train_fused=train_fused,
            train_prices=train_prices,
            train_log_prices=train_log_prices,
            splits_df=splits_df,
            index_dir=index_dir,
        )
        
        mean_smape = eval_results['mean']
        std_smape = eval_results['std']
        
        print(f"  Mean SMAPE: {mean_smape:.4f}% ± {std_smape:.4f}%")
        
        # Store results
        result = {
            'k': k,
            'alpha': alpha,
            'oof_smape': mean_smape,
            'fold_smape_std': std_smape,
        }
        
        # Add per-fold results
        for fold_idx, fold_smape in enumerate(eval_results['folds']):
            result[f'fold_{fold_idx}_smape'] = fold_smape
        
        results.append(result)
        
        # Track best
        if mean_smape < best_smape:
            best_smape = mean_smape
            best_params = {'k': k, 'alpha': alpha}
            print(f"  ✓ New best! SMAPE: {best_smape:.4f}%")
    
    print()
    
    # Convert to DataFrame
    results_df = pd.DataFrame(results)
    
    # Sort by OOF SMAPE (ascending - lower is better)
    results_df = results_df.sort_values('oof_smape').reset_index(drop=True)
    
    # Save results
    output_path = results_dir / "hyperparameter_search_learned.csv"
    results_df.to_csv(output_path, index=False)
    print(f"✓ Saved grid search results to {output_path}")
    print()
    
    # Print summary
    print("=" * 80)
    print("GRID SEARCH RESULTS - ALL CONFIGURATIONS")
    print("=" * 80)
    print()
    print(results_df[['k', 'alpha', 'oof_smape', 'fold_smape_std']].to_string(index=False))
    print()
    
    print("=" * 80)
    print("BEST CONFIGURATION")
    print("=" * 80)
    print(f"\nBest k: {best_params['k']}")
    print(f"Best alpha: {best_params['alpha']}")
    print(f"Mean SMAPE: {best_smape:.4f}%")
    
    best_row = results_df.iloc[0]
    print(f"Std SMAPE: {best_row['fold_smape_std']:.4f}%")
    print("\nPer-fold SMAPE:")
    for fold in range(5):
        print(f"  Fold {fold}: {best_row[f'fold_{fold}_smape']:.4f}%")
    
    print(f"\n✓ Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == '__main__':
    main()

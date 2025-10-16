"""
Hyperparameter tuning via grid search for KNN regressor.
Finds optimal k and alpha parameters via OOF validation.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
from itertools import product
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.models.knn_regressor import KNNRegressor
from src.evaluation.metrics import smape


def evaluate_config(k, alpha, train_fused, train_prices, splits_df, index_dir):
    """
    Evaluate a single hyperparameter configuration.
    
    Returns:
        mean_smape: Average SMAPE across folds
    """
    fold_assignments = splits_df['fold'].values
    n_folds = splits_df['fold'].nunique()
    
    fold_smapes = []
    
    for fold in range(n_folds):
        # Get fold masks
        val_mask = fold_assignments == fold
        train_mask = ~val_mask
        
        # Get validation data
        val_embeddings = train_fused[val_mask]
        val_prices_true = train_prices[val_mask]
        
        # Get train prices
        train_prices_fold = train_prices[train_mask]
        
        # Load fold index
        index_path = index_dir / f"fold_{fold}_train.faiss"
        
        # Create and fit regressor
        regressor = KNNRegressor(k=k, alpha=alpha, use_log_space=True)
        regressor.fit(index_path, train_prices_fold)
        
        # Predict
        val_predictions = regressor.predict(val_embeddings)
        
        # Compute SMAPE
        fold_smape = smape(val_prices_true, val_predictions)
        fold_smapes.append(fold_smape)
    
    # Return mean SMAPE
    return np.mean(fold_smapes)


def main():
    print("=" * 80)
    print("HYPERPARAMETER TUNING - GRID SEARCH")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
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
    train_fused = np.load(fused_emb_path)
    splits_df = pd.read_parquet(splits_path)
    print(f"✓ Loaded {len(train_df):,} samples")
    print()
    
    # Define hyperparameter grid
    k_values = [20, 50, 100, 200]
    alpha_values = [1.0, 5.0, 10.0, 20.0]
    
    print("Hyperparameter Grid:")
    print(f"  k: {k_values}")
    print(f"  alpha: {alpha_values}")
    print(f"  Total configurations: {len(k_values) * len(alpha_values)}")
    print()
    
    # Grid search
    print("=" * 80)
    print("GRID SEARCH")
    print("=" * 80)
    
    results = []
    best_smape = float('inf')
    best_params = None
    
    configs = list(product(k_values, alpha_values))
    
    for k, alpha in tqdm(configs, desc="Grid Search"):
        print(f"\nEvaluating k={k}, alpha={alpha}...")
        
        mean_smape = evaluate_config(
            k=k,
            alpha=alpha,
            train_fused=train_fused,
            train_prices=train_prices,
            splits_df=splits_df,
            index_dir=index_dir,
        )
        
        print(f"  Mean SMAPE: {mean_smape:.4f}")
        
        results.append({
            'k': k,
            'alpha': alpha,
            'smape': mean_smape,
        })
        
        # Track best
        if mean_smape < best_smape:
            best_smape = mean_smape
            best_params = {'k': k, 'alpha': alpha}
            print(f"  ✓ New best! SMAPE: {best_smape:.4f}")
    
    print()
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('smape')
    
    results_path = output_dir / "hyperparameter_search.csv"
    results_df.to_csv(results_path, index=False)
    print(f"✓ Saved grid search results to {results_path}")
    print()
    
    # Print summary
    print("=" * 80)
    print("GRID SEARCH RESULTS")
    print("=" * 80)
    print("\nTop 5 configurations:")
    print(results_df.head(5).to_string(index=False))
    print()
    
    print("=" * 80)
    print("BEST CONFIGURATION")
    print("=" * 80)
    print(f"k: {best_params['k']}")
    print(f"alpha: {best_params['alpha']}")
    print(f"SMAPE: {best_smape:.4f}")
    print()
    
    # Save best params
    best_params_path = output_dir / "best_hyperparameters.json"
    import json
    with open(best_params_path, 'w') as f:
        json.dump({**best_params, 'smape': best_smape}, f, indent=2)
    print(f"✓ Saved best hyperparameters to {best_params_path}")
    
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()


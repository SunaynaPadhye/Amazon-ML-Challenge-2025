"""
Evaluation metrics for price prediction.
Primary metric: SMAPE (Symmetric Mean Absolute Percentage Error)
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional


def smape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-10) -> float:
    """
    Compute Symmetric Mean Absolute Percentage Error (SMAPE).
    
    SMAPE = (100 / n) * Σ |y_pred - y_true| / (|y_true| + |y_pred|)
    
    Args:
        y_true: True values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero
    
    Returns:
        SMAPE value (0-100 scale)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Ensure positive predictions
    y_pred = np.maximum(y_pred, epsilon)
    
    # Compute SMAPE
    numerator = np.abs(y_pred - y_true)
    denominator = np.abs(y_true) + np.abs(y_pred)
    
    # Avoid division by zero
    denominator = np.maximum(denominator, epsilon)
    
    smape_value = 100.0 * np.mean(numerator / denominator)
    
    return smape_value


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Mean Absolute Error (MAE).
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        MAE value
    """
    return np.mean(np.abs(y_pred - y_true))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute Root Mean Squared Error (RMSE).
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        RMSE value
    """
    return np.sqrt(np.mean((y_pred - y_true) ** 2))


def mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-10) -> float:
    """
    Compute Mean Absolute Percentage Error (MAPE).
    
    Args:
        y_true: True values
        y_pred: Predicted values
        epsilon: Small value to avoid division by zero
    
    Returns:
        MAPE value (0-100 scale)
    """
    y_true = np.asarray(y_true).flatten()
    y_pred = np.asarray(y_pred).flatten()
    
    # Avoid division by zero
    y_true_safe = np.maximum(np.abs(y_true), epsilon)
    
    mape_value = 100.0 * np.mean(np.abs((y_true - y_pred) / y_true_safe))
    
    return mape_value


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute all regression metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
    
    Returns:
        Dictionary of metric name -> value
    """
    metrics = {
        'smape': smape(y_true, y_pred),
        'mae': mae(y_true, y_pred),
        'rmse': rmse(y_true, y_pred),
        'mape': mape(y_true, y_pred),
    }
    
    return metrics


def compute_fold_metrics(
    y_true_per_fold: Dict[int, np.ndarray],
    y_pred_per_fold: Dict[int, np.ndarray],
) -> pd.DataFrame:
    """
    Compute metrics for each fold and aggregate.
    
    Args:
        y_true_per_fold: Dict of fold -> true prices
        y_pred_per_fold: Dict of fold -> predicted prices
    
    Returns:
        DataFrame with metrics per fold + mean
    """
    results = []
    
    for fold in sorted(y_true_per_fold.keys()):
        y_true = y_true_per_fold[fold]
        y_pred = y_pred_per_fold[fold]
        
        fold_metrics = compute_all_metrics(y_true, y_pred)
        fold_metrics['fold'] = fold
        fold_metrics['n_samples'] = len(y_true)
        
        results.append(fold_metrics)
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Reorder columns
    cols = ['fold', 'n_samples', 'smape', 'mae', 'rmse', 'mape']
    df = df[cols]
    
    # Add mean row
    mean_row = {
        'fold': 'mean',
        'n_samples': df['n_samples'].sum(),
        'smape': df['smape'].mean(),
        'mae': df['mae'].mean(),
        'rmse': df['rmse'].mean(),
        'mape': df['mape'].mean(),
    }
    df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)
    
    return df


def compute_oof_smape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fold_assignments: np.ndarray,
) -> Dict[str, float]:
    """
    Compute out-of-fold SMAPE.
    
    Args:
        y_true: All true prices (75k)
        y_pred: All predicted prices (75k)
        fold_assignments: Fold assignments (75k)
    
    Returns:
        Dictionary with overall and per-fold SMAPE
    """
    # Overall OOF SMAPE
    oof_smape = smape(y_true, y_pred)
    
    # Per-fold SMAPE
    fold_smapes = {}
    for fold in np.unique(fold_assignments):
        fold_mask = fold_assignments == fold
        fold_smapes[f'fold_{fold}'] = smape(y_true[fold_mask], y_pred[fold_mask])
    
    results = {'oof_smape': oof_smape, **fold_smapes}
    
    return results


def compute_error_statistics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_ids: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Compute per-sample error statistics.
    
    Args:
        y_true: True prices
        y_pred: Predicted prices
        sample_ids: Optional sample identifiers
    
    Returns:
        DataFrame with error statistics per sample
    """
    # Compute errors
    abs_error = np.abs(y_pred - y_true)
    pct_error = 100.0 * abs_error / (np.abs(y_true) + np.abs(y_pred) + 1e-10)
    rel_error = (y_pred - y_true) / (np.abs(y_true) + 1e-10)
    
    # Create DataFrame
    df = pd.DataFrame({
        'y_true': y_true,
        'y_pred': y_pred,
        'abs_error': abs_error,
        'pct_error': pct_error,
        'rel_error': rel_error,
    })
    
    if sample_ids is not None:
        df.insert(0, 'sample_id', sample_ids)
    
    return df


def print_metrics_summary(metrics_df: pd.DataFrame, title: str = "Metrics Summary"):
    """
    Print formatted metrics summary.
    
    Args:
        metrics_df: DataFrame from compute_fold_metrics()
        title: Title for the summary
    """
    print("=" * 80)
    print(title)
    print("=" * 80)
    print()
    print(metrics_df.to_string(index=False))
    print()
    print("=" * 80)


def save_metrics(metrics_df: pd.DataFrame, save_path: str):
    """
    Save metrics to CSV file.
    
    Args:
        metrics_df: DataFrame with metrics
        save_path: Path to save CSV
    """
    metrics_df.to_csv(save_path, index=False)
    print(f"✓ Saved metrics to {save_path}")


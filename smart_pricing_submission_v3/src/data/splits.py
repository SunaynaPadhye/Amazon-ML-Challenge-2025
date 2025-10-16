"""
Cross-validation split generation with GroupKFold to prevent data leakage.
Groups duplicate (catalog_content, image_path) pairs together.
"""

from pathlib import Path
from typing import Tuple, List
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def create_group_id(catalog_content: str, image_path: str) -> int:
    """
    Create a unique group identifier from catalog_content and image_path.
    Duplicate products will have the same group_id.
    
    Args:
        catalog_content: Product catalog text
        image_path: Product image path
    
    Returns:
        group_id: Integer group identifier
    """
    # Combine content and image path
    combined = f"{catalog_content}|{image_path}"
    
    # Hash to integer
    hash_obj = hashlib.md5(combined.encode('utf-8'))
    hash_int = int(hash_obj.hexdigest()[:8], 16)  # Use first 8 hex chars
    
    return hash_int


def generate_groupkfold_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    catalog_col: str = 'catalog_content',
    image_col: str = 'image_path',
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Generate GroupKFold cross-validation splits.
    
    Args:
        df: DataFrame with catalog_content and image_path columns
        n_splits: Number of folds
        catalog_col: Name of catalog content column
        image_col: Name of image path column
        random_state: Random seed for reproducibility
    
    Returns:
        splits_df: DataFrame with columns [sample_id, group_id, fold]
    """
    print(f"Generating {n_splits}-fold GroupKFold splits...")
    print(f"Dataset size: {len(df):,} samples")
    
    # Create group IDs
    print("Creating group IDs from catalog_content + image_path...")
    groups = [
        create_group_id(row[catalog_col], row[image_col])
        for _, row in df.iterrows()
    ]
    groups = np.array(groups)
    
    # Count unique groups
    unique_groups = np.unique(groups)
    print(f"✓ Created {len(unique_groups):,} unique groups")
    
    # Check for duplicates
    n_duplicates = len(df) - len(unique_groups)
    if n_duplicates > 0:
        print(f"⚠️  Found {n_duplicates} duplicate products (same content+image)")
        print(f"   These will be kept in the same fold to prevent leakage")
    else:
        print(f"✓ No duplicate products found")
    
    # Generate splits
    gkf = GroupKFold(n_splits=n_splits)
    
    # Initialize fold assignments (-1 = unassigned)
    fold_assignments = np.full(len(df), -1, dtype=np.int32)
    
    # Assign folds
    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=groups)):
        fold_assignments[val_idx] = fold
    
    # Verify all samples assigned
    assert (fold_assignments >= 0).all(), "Some samples not assigned to any fold"
    
    # Create output DataFrame
    splits_df = pd.DataFrame({
        'sample_id': df['sample_id'].values,
        'group_id': groups,
        'fold': fold_assignments,
    })
    
    # Print fold statistics
    print(f"\n{'='*60}")
    print("Fold Statistics:")
    print(f"{'='*60}")
    for fold in range(n_splits):
        fold_mask = fold_assignments == fold
        n_samples = fold_mask.sum()
        pct = 100 * n_samples / len(df)
        print(f"  Fold {fold}: {n_samples:>6,} samples ({pct:>5.1f}%)")
    print(f"{'='*60}")
    
    # Verify no group appears in multiple folds
    print("\nVerifying no group leakage...")
    for fold in range(n_splits):
        fold_groups = set(splits_df[splits_df['fold'] == fold]['group_id'].values)
        other_folds_mask = splits_df['fold'] != fold
        other_groups = set(splits_df[other_folds_mask]['group_id'].values)
        
        overlap = fold_groups & other_groups
        if len(overlap) > 0:
            raise ValueError(f"Fold {fold} has {len(overlap)} groups that also appear in other folds!")
    
    print("✓ No group leakage detected - all groups contained within single folds")
    
    return splits_df


def get_fold_indices(splits_df: pd.DataFrame, fold: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get train and validation indices for a specific fold.
    
    Args:
        splits_df: DataFrame from generate_groupkfold_splits()
        fold: Fold number (0 to n_splits-1)
    
    Returns:
        train_indices: Indices of training samples
        val_indices: Indices of validation samples
    """
    val_mask = splits_df['fold'] == fold
    train_mask = ~val_mask
    
    train_indices = splits_df[train_mask].index.values
    val_indices = splits_df[val_mask].index.values
    
    return train_indices, val_indices


def save_splits(splits_df: pd.DataFrame, save_path: Path):
    """
    Save splits to parquet file.
    
    Args:
        splits_df: DataFrame from generate_groupkfold_splits()
        save_path: Path to save file (.parquet)
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    splits_df.to_parquet(save_path, index=False)
    
    print(f"\n✓ Saved splits to {save_path}")
    print(f"  Shape: {splits_df.shape}")
    print(f"  Columns: {list(splits_df.columns)}")
    print(f"  Size: {save_path.stat().st_size / 1024:.1f} KB")


def load_splits(load_path: Path) -> pd.DataFrame:
    """Load splits from parquet file."""
    return pd.read_parquet(load_path)


def get_fold_summary(splits_df: pd.DataFrame) -> pd.DataFrame:
    """
    Get summary statistics for all folds.
    
    Args:
        splits_df: DataFrame from generate_groupkfold_splits()
    
    Returns:
        summary_df: DataFrame with fold statistics
    """
    summaries = []
    
    for fold in sorted(splits_df['fold'].unique()):
        fold_mask = splits_df['fold'] == fold
        n_samples = fold_mask.sum()
        n_groups = splits_df[fold_mask]['group_id'].nunique()
        
        summaries.append({
            'fold': fold,
            'n_samples': n_samples,
            'n_groups': n_groups,
            'pct_samples': 100 * n_samples / len(splits_df),
        })
    
    summary_df = pd.DataFrame(summaries)
    return summary_df


def validate_no_leakage(splits_df: pd.DataFrame) -> bool:
    """
    Validate that no group appears in multiple folds.
    
    Args:
        splits_df: DataFrame from generate_groupkfold_splits()
    
    Returns:
        valid: True if no leakage detected
    """
    n_folds = splits_df['fold'].nunique()
    
    for fold in range(n_folds):
        fold_groups = set(splits_df[splits_df['fold'] == fold]['group_id'].values)
        
        for other_fold in range(n_folds):
            if other_fold == fold:
                continue
            
            other_groups = set(splits_df[splits_df['fold'] == other_fold]['group_id'].values)
            overlap = fold_groups & other_groups
            
            if len(overlap) > 0:
                print(f"❌ Leakage detected: Fold {fold} and {other_fold} share {len(overlap)} groups")
                return False
    
    print("✓ No leakage: All groups are contained within single folds")
    return True


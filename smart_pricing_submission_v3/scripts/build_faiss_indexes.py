"""
Build FAISS similarity search indexes for retrieval.
Creates:
  1. Full train index (75k) for test predictions
  2. Fold-specific indexes (5 × 60k) for validation
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.retrieval.index import build_full_train_index, build_fold_indexes


def main():
    print("=" * 80)
    print("FAISS INDEX BUILDING")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Paths
    fused_emb_path = PROJECT_ROOT / "artifacts/embeddings/fused/train_fused_embeddings.npy"
    splits_path = PROJECT_ROOT / "artifacts/splits/groupkfold_splits.parquet"
    
    output_dir_baseline = PROJECT_ROOT / "artifacts/faiss/baseline"
    output_dir_folds = PROJECT_ROOT / "artifacts/faiss/cv_folds"
    output_dir_baseline.mkdir(parents=True, exist_ok=True)
    output_dir_folds.mkdir(parents=True, exist_ok=True)
    
    # Load fused embeddings
    print(f"Loading fused embeddings from {fused_emb_path}...")
    train_fused = np.load(fused_emb_path)
    print(f"✓ Loaded train embeddings: {train_fused.shape}")
    print()
    
    # Load splits
    print(f"Loading CV splits from {splits_path}...")
    splits_df = pd.read_parquet(splits_path)
    print(f"✓ Loaded splits: {splits_df.shape}")
    print(f"  Folds: {splits_df['fold'].nunique()}")
    print()
    
    # Build full train index
    print("=" * 80)
    print("Building FULL TRAIN INDEX (for test predictions)")
    print("=" * 80)
    full_index_path = output_dir_baseline / "train_index_full.faiss"
    build_full_train_index(
        embeddings=train_fused,
        output_path=full_index_path,
        dimension=train_fused.shape[1],
    )
    print()
    
    # Build fold-specific indexes
    print("=" * 80)
    print("Building FOLD-SPECIFIC INDEXES (for validation)")
    print("=" * 80)
    fold_assignments = splits_df['fold'].values
    n_folds = splits_df['fold'].nunique()
    
    fold_index_paths = build_fold_indexes(
        embeddings=train_fused,
        fold_assignments=fold_assignments,
        n_folds=n_folds,
        output_dir=output_dir_folds,
        dimension=train_fused.shape[1],
    )
    print()
    
    # Summary
    print("=" * 80)
    print("INDEX BUILDING COMPLETE")
    print("=" * 80)
    print(f"\nFull train index:")
    print(f"  Path: {full_index_path}")
    print(f"  Vectors: {len(train_fused):,}")
    print(f"  Purpose: Predict test set")
    
    print(f"\nFold-specific indexes ({n_folds} folds):")
    for fold, index_path in fold_index_paths.items():
        print(f"  Fold {fold}: {index_path.name}")
    print(f"  Purpose: Out-of-fold validation")
    
    # Calculate total size
    total_size = sum(
        p.stat().st_size 
        for p in [full_index_path] + list(fold_index_paths.values())
    )
    total_size_mb = total_size / (1024 * 1024)
    
    print(f"\nTotal index size: {total_size_mb:.1f} MB")
    print(f"\n✓ Ready for KNN price prediction (Phase F)")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()


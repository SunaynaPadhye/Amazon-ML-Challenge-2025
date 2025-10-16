"""
Generate GroupKFold cross-validation splits for training data.
"""

import sys
from pathlib import Path
import pandas as pd
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.data.splits import generate_groupkfold_splits, validate_no_leakage, get_fold_summary, save_splits


def main():
    print("=" * 80)
    print("GROUPKFOLD CROSS-VALIDATION SPLITS GENERATION")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Paths
    data_path = PROJECT_ROOT / "../DATA/Processed_data/train_v2.csv"
    output_dir = PROJECT_ROOT / "artifacts/splits"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "groupkfold_splits.parquet"
    
    # Load train data
    print(f"Loading train data from {data_path}...")
    train_df = pd.read_csv(data_path)
    print(f"✓ Loaded {len(train_df):,} rows")
    print(f"  Columns: {list(train_df.columns)}")
    print()
    
    # Generate splits
    splits_df = generate_groupkfold_splits(
        df=train_df,
        n_splits=5,
        catalog_col='catalog_content',
        image_col='image_path',
        random_state=42,
    )
    print()
    
    # Validate no leakage
    print("=" * 60)
    print("Validating splits...")
    print("=" * 60)
    is_valid = validate_no_leakage(splits_df)
    if not is_valid:
        raise ValueError("Leakage detected in splits!")
    print()
    
    # Print summary
    print("=" * 60)
    print("Fold Summary")
    print("=" * 60)
    summary_df = get_fold_summary(splits_df)
    print(summary_df.to_string(index=False))
    print()
    
    # Save splits
    save_splits(splits_df, output_path)
    print()
    
    # Summary
    print("=" * 80)
    print("SPLITS GENERATION COMPLETE")
    print("=" * 80)
    print(f"Total samples: {len(splits_df):,}")
    print(f"Number of folds: {splits_df['fold'].nunique()}")
    print(f"Unique groups: {splits_df['group_id'].nunique()}")
    print(f"Output: {output_path}")
    print(f"\n✓ Ready for FAISS index building")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()


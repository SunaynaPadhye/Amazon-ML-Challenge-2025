"""
Standardize numeric features from parsed data.
Fits scaler on train, transforms both train and test.
"""

import sys
from pathlib import Path
import pandas as pd
import yaml
from datetime import datetime

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.embeddings.numeric import NumericProjector, select_numeric_features, save_numeric_embeddings


def main():
    print("=" * 80)
    print("NUMERIC FEATURE PROJECTION")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Paths
    parsed_dir = PROJECT_ROOT / "artifacts/features/basic_numeric"
    train_path = parsed_dir / "train_features.parquet"
    test_path = parsed_dir / "test_features.parquet"
    
    output_dir = PROJECT_ROOT / "artifacts/embeddings/numeric"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading feature data...")
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    print(f"✓ Train: {train_df.shape}")
    print(f"✓ Test: {test_df.shape}")
    print()
    
    # Select numeric features
    print("Selecting numeric features...")
    numeric_cols = select_numeric_features(train_df)
    print()
    
    # Initialize projector
    projector = NumericProjector(feature_cols=numeric_cols, fill_na=0.0)
    
    # Fit on train
    print("Fitting scaler on train data...")
    projector.fit(train_df)
    print()
    
    # Transform train
    print("Transforming train features...")
    train_scaled = projector.transform(train_df)
    print(f"✓ Train scaled shape: {train_scaled.shape}")
    print()
    
    # Transform test
    print("Transforming test features...")
    test_scaled = projector.transform(test_df)
    print(f"✓ Test scaled shape: {test_scaled.shape}")
    print()
    
    # Save train embeddings
    train_output_path = output_dir / "train_numeric_scaled.npy"
    train_metadata = {
        'dataset': 'train',
        'n_samples': len(train_scaled),
        'n_features': train_scaled.shape[1],
        'feature_names': numeric_cols,
        'scaler': 'StandardScaler',
        'extracted_at': datetime.now().isoformat(),
    }
    save_numeric_embeddings(train_scaled, train_output_path, train_metadata)
    print()
    
    # Save test embeddings
    test_output_path = output_dir / "test_numeric_scaled.npy"
    test_metadata = {
        'dataset': 'test',
        'n_samples': len(test_scaled),
        'n_features': test_scaled.shape[1],
        'feature_names': numeric_cols,
        'scaler': 'StandardScaler',
        'extracted_at': datetime.now().isoformat(),
    }
    save_numeric_embeddings(test_scaled, test_output_path, test_metadata)
    print()
    
    # Save scaler
    scaler_path = output_dir / "scaler.pkl"
    projector.save(scaler_path)
    print()
    
    # Save feature names
    feature_names_path = output_dir / "numeric_feature_names.txt"
    with open(feature_names_path, 'w') as f:
        for col in numeric_cols:
            f.write(f"{col}\n")
    print(f"✓ Saved feature names to {feature_names_path}")
    print()
    
    # Feature statistics
    print("Feature statistics (fitted on train):")
    stats_df = projector.get_feature_stats()
    print(stats_df.head(10).to_string(index=False))
    if len(stats_df) > 10:
        print(f"  ... and {len(stats_df) - 10} more features")
    print()
    
    # Summary
    print("=" * 80)
    print("NUMERIC FEATURE PROJECTION COMPLETE")
    print("=" * 80)
    print(f"Train scaled: {train_scaled.shape}")
    print(f"Test scaled: {test_scaled.shape}")
    print(f"Output directory: {output_dir}")
    print(f"\nFiles created:")
    print(f"  - train_numeric_scaled.npy")
    print(f"  - train_numeric_scaled.json")
    print(f"  - test_numeric_scaled.npy")
    print(f"  - test_numeric_scaled.json")
    print(f"  - scaler.pkl")
    print(f"  - numeric_feature_names.txt")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()


"""
Numeric feature standardization and projection.
For Phase D: Simple standardization (zero mean, unit variance)
For Phase E: Add learned linear projection to embedding dimension
"""

from pathlib import Path
from typing import List, Optional
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler


class NumericProjector:
    """
    Standardize numeric features and optionally project to embedding space.
    
    Usage:
        projector = NumericProjector(feature_cols=['log_value', 'log_pack_count', ...])
        projector.fit(train_df)
        train_scaled = projector.transform(train_df)
        test_scaled = projector.transform(test_df)
    """
    
    def __init__(
        self,
        feature_cols: Optional[List[str]] = None,
        fill_na: float = 0.0,
    ):
        """
        Args:
            feature_cols: List of numeric feature column names
            fill_na: Value to fill NaN/inf values with
        """
        self.feature_cols = feature_cols
        self.fill_na = fill_na
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.n_features = None
    
    def _validate_and_prepare(self, df: pd.DataFrame) -> np.ndarray:
        """Extract and validate numeric features from dataframe."""
        if self.feature_cols is None:
            raise ValueError("feature_cols must be set before using the projector")
        
        # Extract features
        X = df[self.feature_cols].values.astype(np.float32)
        
        # Handle NaN/inf
        X = np.nan_to_num(X, nan=self.fill_na, posinf=self.fill_na, neginf=self.fill_na)
        
        return X
    
    def fit(self, df: pd.DataFrame):
        """
        Fit the scaler on training data.
        
        Args:
            df: Training dataframe with numeric features
        """
        X = self._validate_and_prepare(df)
        self.scaler.fit(X)
        self.is_fitted = True
        self.n_features = X.shape[1]
        
        print(f"✓ Fitted NumericProjector on {len(df)} samples")
        print(f"  Features: {self.n_features}")
        print(f"  Mean: {self.scaler.mean_[:5]}")  # Show first 5
        print(f"  Std: {self.scaler.scale_[:5]}")
    
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform features using fitted scaler.
        
        Args:
            df: Dataframe with numeric features
        
        Returns:
            Standardized features (N, n_features)
        """
        if not self.is_fitted:
            raise RuntimeError("Must call fit() before transform()")
        
        X = self._validate_and_prepare(df)
        X_scaled = self.scaler.transform(X)
        
        return X_scaled.astype(np.float32)
    
    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(df)
        return self.transform(df)
    
    def save(self, save_path: Path):
        """
        Save fitted scaler to disk.
        
        Args:
            save_path: Path to save pickle file
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted projector")
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            'scaler': self.scaler,
            'feature_cols': self.feature_cols,
            'fill_na': self.fill_na,
            'n_features': self.n_features,
            'is_fitted': self.is_fitted,
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(state, f)
        
        print(f"✓ Saved NumericProjector to {save_path}")
    
    @staticmethod
    def load(load_path: Path) -> 'NumericProjector':
        """Load fitted scaler from disk."""
        with open(load_path, 'rb') as f:
            state = pickle.load(f)
        
        projector = NumericProjector(
            feature_cols=state['feature_cols'],
            fill_na=state['fill_na'],
        )
        projector.scaler = state['scaler']
        projector.n_features = state['n_features']
        projector.is_fitted = state['is_fitted']
        
        print(f"✓ Loaded NumericProjector from {load_path}")
        print(f"  Features: {projector.n_features}")
        
        return projector
    
    def get_feature_stats(self) -> pd.DataFrame:
        """Get statistics of fitted scaler."""
        if not self.is_fitted:
            raise RuntimeError("Must fit before getting stats")
        
        stats_df = pd.DataFrame({
            'feature': self.feature_cols,
            'mean': self.scaler.mean_,
            'std': self.scaler.scale_,
        })
        
        return stats_df


def select_numeric_features(df: pd.DataFrame) -> List[str]:
    """
    Automatically select numeric features from feature dataframe.
    Excludes: sample_id, text columns, categorical indicators.
    
    Args:
        df: Feature dataframe
    
    Returns:
        List of numeric feature column names
    """
    # Exclude columns
    exclude_cols = [
        'sample_id',
        'item_name',
        'brand',
        'unit',
        'unit_family',
        'bullet_points',
        'product_description',
    ]
    
    # Select numeric columns
    numeric_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue
        
        # Check if numeric type
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)
    
    print(f"Selected {len(numeric_cols)} numeric features:")
    for col in numeric_cols:
        print(f"  - {col}")
    
    return numeric_cols


def save_numeric_embeddings(
    embeddings: np.ndarray,
    save_path: Path,
    metadata: Optional[dict] = None,
):
    """
    Save numeric embeddings to disk.
    
    Args:
        embeddings: (N, dim) numpy array
        save_path: Path to save file (.npy)
        metadata: Optional metadata dict
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    np.save(save_path, embeddings)
    print(f"✓ Saved numeric embeddings to {save_path}")
    print(f"  Shape: {embeddings.shape}")
    print(f"  Dtype: {embeddings.dtype}")
    print(f"  Size: {embeddings.nbytes / 1024:.1f} KB")
    
    # Sanity checks
    print(f"\n  Sanity checks:")
    print(f"    Mean: {embeddings.mean():.6f} (should be ~0)")
    print(f"    Std: {embeddings.std():.6f} (should be ~1)")
    print(f"    Min: {embeddings.min():.3f}")
    print(f"    Max: {embeddings.max():.3f}")
    print(f"    NaN count: {np.isnan(embeddings).sum()}")
    
    # Save metadata
    if metadata is not None:
        import json
        meta_path = save_path.with_suffix('.json')
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"✓ Saved metadata to {meta_path}")


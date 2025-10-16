"""Feature engineering transforms for parsed product data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


def generate_numeric_features(parsed_df: pd.DataFrame) -> pd.DataFrame:
    """Generate engineered numeric features from parsed data.
    
    Features generated:
    - log_value: log(total quantity + 1) for modeling
    - log_per_unit_quantity: log(per-unit size + 1)
    - has_pack: boolean if pack_count > 1
    - has_per_unit: boolean if per_unit_quantity exists
    - has_bullets: boolean if bullet points exist
    - has_description: boolean if product description exists
    - has_quantity_mismatch: boolean if per_unit × pack ≠ value (data quality signal)
    - quantity_mismatch_ratio: (per_unit × pack) / value (1.0 = consistent)
    - log_mismatch_ratio: log distance from 1.0 (measures inconsistency)
    - unit_family_encoded: one-hot encoding of unit_family
    - value_to_per_unit_ratio: total / per-unit (pack size indicator)
    
    Args:
        parsed_df: DataFrame from parsing_deterministic
        
    Returns:
        DataFrame with additional feature columns
    """
    df = parsed_df.copy()
    
    # Log transforms for quantities (handle nulls and zeros)
    df['log_value'] = np.log1p(df['value'].fillna(0))
    df['log_per_unit_quantity'] = np.log1p(df['per_unit_quantity'].fillna(0))
    
    # Boolean features
    df['has_pack'] = (df['pack_count'].fillna(1) > 1).astype(int)
    df['has_per_unit'] = df['per_unit_quantity'].notna().astype(int)
    df['has_brand'] = df['has_brand'].astype(int)
    df['has_bullets'] = (df['bullet_points'].notna()).astype(int)
    df['has_description'] = (df['product_description'].notna()).astype(int)
    
    # Data quality features (quantity validation)
    df['has_quantity_mismatch'] = df['has_quantity_mismatch'].astype(int)
    df['quantity_mismatch_ratio'] = df['quantity_mismatch_ratio'].fillna(1.0)  # 1.0 = no mismatch
    df['log_mismatch_ratio'] = np.log1p(np.abs(df['quantity_mismatch_ratio'] - 1.0))  # Distance from 1.0
    
    # Pack features
    df['pack_count_filled'] = df['pack_count'].fillna(1)
    df['log_pack_count'] = np.log1p(df['pack_count_filled'])
    
    # Bullet point features
    df['num_bullet_points_norm'] = df['num_bullet_points'] / 10.0  # Normalize to 0-1 range
    
    # Value ratios (useful for understanding pack sizes)
    # value / per_unit should roughly equal pack_count
    df['value_to_per_unit_ratio'] = df['value'] / (df['per_unit_quantity'] + 1e-6)
    df['value_to_per_unit_ratio'] = df['value_to_per_unit_ratio'].fillna(0)
    
    # Unit family one-hot encoding
    unit_family_dummies = pd.get_dummies(df['unit_family'], prefix='unit_family', dummy_na=True)
    df = pd.concat([df, unit_family_dummies], axis=1)
    
    # Text length features
    df['item_name_length'] = df['item_name'].fillna('').str.len()
    df['bullet_points_length'] = df['bullet_points'].fillna('').str.len()
    df['description_length'] = df['product_description'].fillna('').str.len()
    
    # Log transforms of text lengths
    df['log_item_name_length'] = np.log1p(df['item_name_length'])
    df['log_bullet_points_length'] = np.log1p(df['bullet_points_length'])
    df['log_description_length'] = np.log1p(df['description_length'])
    
    return df


def prepare_modeling_features(
    features_df: pd.DataFrame,
    feature_cols: Optional[list[str]] = None
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare final feature matrix for modeling.
    
    Args:
        features_df: DataFrame with all engineered features
        feature_cols: Optional list of columns to include. If None, auto-select.
        
    Returns:
        Tuple of (feature_df, feature_names)
    """
    if feature_cols is None:
        # Auto-select numeric and boolean features
        feature_cols = [
            'log_value',
            'log_per_unit_quantity',
            'log_pack_count',
            'has_pack',
            'has_per_unit',
            'has_brand',
            'has_bullets',
            'has_description',
            'has_quantity_mismatch',  # Data quality signal
            'num_bullet_points_norm',
            'value_to_per_unit_ratio',
            'quantity_mismatch_ratio',  # Quantity validation metric
            'log_mismatch_ratio',  # Log-scale mismatch distance
            'log_item_name_length',
            'log_bullet_points_length',
            'log_description_length',
        ]
        
        # Add unit family features
        unit_family_cols = [col for col in features_df.columns if col.startswith('unit_family_')]
        feature_cols.extend(unit_family_cols)
    
    # Select and fill any remaining nulls
    feature_df = features_df[feature_cols].fillna(0)
    
    return feature_df, feature_cols


def save_features(
    features_df: pd.DataFrame,
    output_path: str | Path,
    feature_manifest_path: Optional[str | Path] = None
) -> None:
    """Save features and optionally a manifest describing them.
    
    Args:
        features_df: DataFrame with features
        output_path: Path to save features parquet
        feature_manifest_path: Optional path to save feature list
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    features_df.to_parquet(output_path, index=False)
    print(f"Saved features to {output_path}")
    print(f"  Shape: {features_df.shape}")
    print(f"  Columns: {len(features_df.columns)}")
    
    if feature_manifest_path:
        manifest_path = Path(feature_manifest_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(manifest_path, 'w') as f:
            f.write("# Feature Manifest\n\n")
            f.write(f"Total features: {len(features_df.columns)}\n\n")
            f.write("Features:\n")
            for col in features_df.columns:
                f.write(f"- {col}\n")
        
        print(f"Saved feature manifest to {manifest_path}")


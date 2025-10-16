"""Deterministic regex-based parsing for catalog content.

This parser extracts structured fields from the catalog_content using
regex patterns and string parsing. It's fast, reliable, and doesn't
require GPU resources.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class ParsedProduct:
    """Structured product information extracted from catalog."""
    
    sample_id: int
    
    # Basic fields
    item_name: Optional[str] = None
    brand: Optional[str] = None
    
    # Quantity fields
    value: Optional[float] = None  # Total quantity (from labeled field)
    unit: Optional[str] = None
    pack_count: Optional[int] = None  # Number of items in pack
    per_unit_quantity: Optional[float] = None  # Quantity per single item (from item name)
    
    # Quantity validation fields (for data quality signals)
    quantity_mismatch_ratio: Optional[float] = None  # (per_unit × pack) / value
    has_quantity_mismatch: bool = False  # True if mismatch > 5%
    
    # Derived fields
    unit_family: Optional[str] = None  # mass, volume, count, length
    
    # Text fields
    bullet_points: Optional[str] = None  # Concatenated bullet points
    product_description: Optional[str] = None
    
    # Metadata
    has_brand: bool = False
    num_bullet_points: int = 0


# Unit family mappings
VOLUME_UNITS = {'fl oz', 'fluid ounce', 'ml', 'milliliter', 'l', 'liter', 'gallon', 'quart', 'pint', 'cup'}
MASS_UNITS = {'oz', 'ounce', 'lb', 'pound', 'g', 'gram', 'kg', 'kilogram', 'mg', 'milligram'}
COUNT_UNITS = {'count', 'piece', 'item', 'pack', 'box', 'bag', 'bottle', 'can'}
LENGTH_UNITS = {'inch', 'in', 'ft', 'foot', 'cm', 'centimeter', 'meter', 'm'}


def classify_unit_family(unit: Optional[str]) -> Optional[str]:
    """Classify a unit into its family (volume, mass, count, length)."""
    if not unit:
        return None
    
    unit_lower = unit.lower().strip()
    
    # Check for exact matches or substrings
    if any(u in unit_lower for u in VOLUME_UNITS):
        return 'volume'
    elif any(u in unit_lower for u in MASS_UNITS):
        return 'mass'
    elif any(u in unit_lower for u in COUNT_UNITS):
        return 'count'
    elif any(u in unit_lower for u in LENGTH_UNITS):
        return 'length'
    
    return None


def extract_brand_from_item_name(item_name: str) -> Optional[str]:
    """Extract brand from item name (first word/phrase before comma or colon)."""
    if not item_name:
        return None
    
    # Common patterns: "Brand Name: Product" or "Brand Name, Product"
    # Take first segment before comma or colon
    for sep in [':', ',']:
        if sep in item_name:
            brand_candidate = item_name.split(sep)[0].strip()
            # If it's reasonable length (not the whole name)
            if 2 <= len(brand_candidate.split()) <= 4:
                return brand_candidate
    
    # Fallback: first word if it looks like a brand (capitalized)
    words = item_name.split()
    if words and words[0][0].isupper() and len(words[0]) > 2:
        return words[0]
    
    return None


def extract_per_unit_quantity(item_name: str) -> Optional[float]:
    """Extract per-unit quantity from item name.
    
    Examples:
        "Product Name, 12 Ounce (Pack of 6)" → 12.0
        "Item 16.9 fl oz bottle" → 16.9
        "Something 2.5oz jar" → 2.5
    """
    if not item_name:
        return None
    
    # Pattern: number followed by space/dash and unit, before "(Pack" or at end
    # Look for: "12 Ounce", "16.9 fl oz", "2.5oz", etc.
    # Priority: quantity closest to pack notation or end of name
    
    patterns = [
        # "12 Ounce" or "12 oz" with space
        r'(\d+\.?\d*)\s+(Ounce|Fl\s?Oz|Fluid\s?Ounce|oz|ml|gram|g|kg|lb|pound|l|liter)',
        # "12oz" no space
        r'(\d+\.?\d*)(oz|ml|g|kg|lb)',
    ]
    
    matches = []
    for pattern in patterns:
        for match in re.finditer(pattern, item_name, re.IGNORECASE):
            qty = float(match.group(1))
            pos = match.start()
            matches.append((qty, pos))
    
    if not matches:
        return None
    
    # Prefer quantity that appears before "(Pack" or later in the name
    pack_pos = item_name.find('(Pack')
    if pack_pos > 0:
        # Take the last quantity before pack notation
        before_pack = [m for m in matches if m[1] < pack_pos]
        if before_pack:
            return before_pack[-1][0]
    
    # Otherwise take the first quantity found
    return matches[0][0]


def extract_pack_count(item_name: str) -> Optional[int]:
    """Extract pack count from item name."""
    if not item_name:
        return None
    
    # Look for patterns like "(Pack of 6)", "(Pack of 12)", etc.
    pack_match = re.search(r'\(Pack of (\d+)\)', item_name, re.IGNORECASE)
    if pack_match:
        return int(pack_match.group(1))
    
    # Look for patterns like "6-Pack", "12 Pack", etc.
    pack_match = re.search(r'(\d+)[\s-]?Pack', item_name, re.IGNORECASE)
    if pack_match:
        return int(pack_match.group(1))
    
    # Look for abbreviated patterns: "PK- 6", "PK-6", "PK 6", "pk-12", etc.
    pack_match = re.search(r'PK[\s-]+(\d+)', item_name, re.IGNORECASE)
    if pack_match:
        return int(pack_match.group(1))
    
    # Look for "6 pk", "12pk", etc. at word boundaries
    pack_match = re.search(r'(\d+)[\s-]?pk\b', item_name, re.IGNORECASE)
    if pack_match:
        return int(pack_match.group(1))
    
    return None


def parse_catalog_content(sample_id: int, catalog_content: str) -> ParsedProduct:
    """Parse catalog content using deterministic rules.
    
    Args:
        sample_id: Unique identifier for the sample
        catalog_content: Multi-line text with structured product information
        
    Returns:
        ParsedProduct with extracted fields
    """
    product = ParsedProduct(sample_id=sample_id)
    
    if not catalog_content or not isinstance(catalog_content, str):
        return product
    
    lines = catalog_content.strip().split('\n')
    
    # Parse line by line
    bullet_points = []
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        # Item Name
        if line.startswith('Item Name:'):
            product.item_name = line.replace('Item Name:', '').strip()
            product.brand = extract_brand_from_item_name(product.item_name)
            product.has_brand = product.brand is not None
            product.pack_count = extract_pack_count(product.item_name)
            product.per_unit_quantity = extract_per_unit_quantity(product.item_name)
        
        # Bullet Points
        elif line.startswith('Bullet Point'):
            # Extract content after the colon
            if ':' in line:
                bullet_content = line.split(':', 1)[1].strip()
                bullet_points.append(bullet_content)
        
        # Product Description
        elif line.startswith('Product Description:'):
            product.product_description = line.replace('Product Description:', '').strip()
        
        # Value
        elif line.startswith('Value:'):
            value_str = line.replace('Value:', '').strip()
            try:
                product.value = float(value_str)
            except (ValueError, TypeError):
                product.value = None
        
        # Unit
        elif line.startswith('Unit:'):
            product.unit = line.replace('Unit:', '').strip()
            product.unit_family = classify_unit_family(product.unit)
    
    # Post-processing
    if bullet_points:
        product.bullet_points = ' | '.join(bullet_points)
        product.num_bullet_points = len(bullet_points)
    
    # Cross-validation: Check if per_unit × pack = value
    # Store validation status and mismatch ratio as features
    product.quantity_mismatch_ratio = None
    product.has_quantity_mismatch = False
    
    if (product.per_unit_quantity is not None and 
        product.pack_count is not None and 
        product.value is not None and
        product.value > 0):
        expected_value = product.per_unit_quantity * product.pack_count
        product.quantity_mismatch_ratio = expected_value / product.value
        
        # Flag if mismatch is > 5% (could indicate data quality issue)
        if abs(expected_value - product.value) / product.value > 0.05:
            product.has_quantity_mismatch = True
            # Trust the labeled `value` field as ground truth
            # but the mismatch features will signal potential data quality issues
    
    # If we have per_unit_quantity and value but no pack_count, derive it
    if (product.per_unit_quantity is not None and 
        product.per_unit_quantity > 0 and
        product.value is not None and 
        product.pack_count is None):
        derived_pack = product.value / product.per_unit_quantity
        # Only use if it's close to an integer and finite
        if np.isfinite(derived_pack) and abs(derived_pack - round(derived_pack)) < 0.1:
            product.pack_count = int(round(derived_pack))
    
    return product


def parse_dataset(csv_path: str | Path, output_path: Optional[str | Path] = None) -> pd.DataFrame:
    """Parse entire dataset and return DataFrame.
    
    Args:
        csv_path: Path to train/test CSV file
        output_path: Optional path to save parsed results
        
    Returns:
        DataFrame with all parsed fields
    """
    df = pd.read_csv(csv_path)
    
    parsed_records = []
    for _, row in df.iterrows():
        parsed = parse_catalog_content(
            sample_id=row['sample_id'],
            catalog_content=row['catalog_content']
        )
        parsed_records.append(parsed.__dict__)
    
    result_df = pd.DataFrame(parsed_records)
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result_df.to_parquet(output_path, index=False)
        print(f"Saved parsed data to {output_path}")
    
    return result_df


def get_parsing_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate summary statistics about parsing coverage."""
    summary = {
        'total_records': len(df),
        'item_name_coverage': (df['item_name'].notna().sum() / len(df) * 100),
        'brand_coverage': (df['brand'].notna().sum() / len(df) * 100),
        'value_coverage': (df['value'].notna().sum() / len(df) * 100),
        'unit_coverage': (df['unit'].notna().sum() / len(df) * 100),
        'pack_count_coverage': (df['pack_count'].notna().sum() / len(df) * 100),
        'unit_family_coverage': (df['unit_family'].notna().sum() / len(df) * 100),
        'bullet_points_coverage': (df['bullet_points'].notna().sum() / len(df) * 100),
        'product_description_coverage': (df['product_description'].notna().sum() / len(df) * 100),
        'avg_bullet_points': df['num_bullet_points'].mean(),
    }
    return summary


"""
Extract text embeddings from catalog content using BGE encoder.
Processes train and test datasets and saves embeddings to artifacts.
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

from src.embeddings.text import TextEncoder, prepare_catalog_text


def main():
    print("=" * 80)
    print("TEXT EMBEDDING EXTRACTION")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Load config
    config_path = PROJECT_ROOT / "configs" / "base.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Paths
    train_path = PROJECT_ROOT / "../DATA/Processed_data/train_v2.csv"
    test_path = PROJECT_ROOT / "../DATA/Processed_data/test_v2.csv"
    
    parsed_dir = PROJECT_ROOT / "artifacts/features/basic_numeric"
    train_parsed_path = parsed_dir / "train_parsed.parquet"
    test_parsed_path = parsed_dir / "test_parsed.parquet"
    
    output_dir = PROJECT_ROOT / "artifacts/embeddings/text"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Embedding config
    text_config = config['embeddings']['text']
    model_name = text_config['model_name']
    batch_size = text_config['batch_size']
    device = text_config['device']
    normalize = text_config['normalize']
    
    print(f"Configuration:")
    print(f"  Model: {model_name}")
    print(f"  Batch size: {batch_size}")
    print(f"  Device: {device}")
    print(f"  Normalize: {normalize}")
    print()
    
    # Initialize encoder
    encoder = TextEncoder(
        model_name=model_name,
        device=device,
        normalize=normalize,
    )
    print()
    
    # Process train dataset
    print("=" * 80)
    print("Processing TRAIN dataset")
    print("=" * 80)
    
    train_df = pd.read_parquet(train_parsed_path)
    print(f"Loaded {len(train_df):,} rows from train_parsed.parquet")
    
    # Prepare catalog texts
    print("Preparing catalog texts...")
    train_texts = [
        prepare_catalog_text(
            row['item_name'],
            row['bullet_points'],
            row['product_description']
        )
        for _, row in train_df.iterrows()
    ]
    print(f"✓ Prepared {len(train_texts):,} text samples")
    print(f"  Example text (first 200 chars):")
    print(f"  {train_texts[0][:200]}...")
    print()
    
    # Extract embeddings
    print(f"Extracting text embeddings (batch_size={batch_size})...")
    train_embeddings = encoder.encode(
        train_texts,
        batch_size=batch_size,
        show_progress=True,
        convert_to_numpy=True,
    )
    print()
    
    # Save embeddings
    train_output_path = output_dir / "train_text_embeddings.npy"
    metadata = {
        'dataset': 'train',
        'model_name': model_name,
        'embedding_dim': encoder.embedding_dim,
        'n_samples': len(train_embeddings),
        'normalize': normalize,
        'extracted_at': datetime.now().isoformat(),
    }
    encoder.save_embeddings(train_embeddings, train_output_path, metadata)
    print()
    
    # Process test dataset
    print("=" * 80)
    print("Processing TEST dataset")
    print("=" * 80)
    
    test_df = pd.read_parquet(test_parsed_path)
    print(f"Loaded {len(test_df):,} rows from test_parsed.parquet")
    
    # Prepare catalog texts
    print("Preparing catalog texts...")
    test_texts = [
        prepare_catalog_text(
            row['item_name'],
            row['bullet_points'],
            row['product_description']
        )
        for _, row in test_df.iterrows()
    ]
    print(f"✓ Prepared {len(test_texts):,} text samples")
    print()
    
    # Extract embeddings
    print(f"Extracting text embeddings (batch_size={batch_size})...")
    test_embeddings = encoder.encode(
        test_texts,
        batch_size=batch_size,
        show_progress=True,
        convert_to_numpy=True,
    )
    print()
    
    # Save embeddings
    test_output_path = output_dir / "test_text_embeddings.npy"
    metadata['dataset'] = 'test'
    metadata['n_samples'] = len(test_embeddings)
    encoder.save_embeddings(test_embeddings, test_output_path, metadata)
    print()
    
    # Summary
    print("=" * 80)
    print("TEXT EMBEDDING EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"Train embeddings: {train_embeddings.shape}")
    print(f"Test embeddings: {test_embeddings.shape}")
    print(f"Output directory: {output_dir}")
    print(f"\nFiles created:")
    print(f"  - train_text_embeddings.npy")
    print(f"  - train_text_embeddings.json")
    print(f"  - test_text_embeddings.npy")
    print(f"  - test_text_embeddings.json")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()


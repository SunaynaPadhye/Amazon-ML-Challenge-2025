"""
Extract image embeddings from product images using OpenCLIP encoder.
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

from src.embeddings.image import ImageEncoder


def main():
    print("=" * 80)
    print("IMAGE EMBEDDING EXTRACTION")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Load config
    config_path = PROJECT_ROOT / "configs" / "base.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Paths
    data_root = PROJECT_ROOT / "../DATA/Processed_data"
    train_csv = data_root / "train_v2.csv"
    test_csv = data_root / "test_v2.csv"
    
    output_dir = PROJECT_ROOT / "artifacts/embeddings/image"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Embedding config
    image_config = config['embeddings']['image']
    model_name = image_config['model_name']
    pretrained = image_config['pretrained']
    batch_size = image_config['batch_size']
    device = image_config['device']
    normalize = image_config['normalize']
    
    print(f"Configuration:")
    print(f"  Model: {model_name}")
    print(f"  Pretrained: {pretrained}")
    print(f"  Batch size: {batch_size}")
    print(f"  Device: {device}")
    print(f"  Normalize: {normalize}")
    print()
    
    # Initialize encoder
    encoder = ImageEncoder(
        model_name=model_name,
        pretrained=pretrained,
        device=device,
        normalize=normalize,
    )
    print()
    
    # Process train dataset
    print("=" * 80)
    print("Processing TRAIN dataset")
    print("=" * 80)
    
    train_df = pd.read_csv(train_csv)
    print(f"Loaded {len(train_df):,} rows from train_v2.csv")
    
    # Get image paths (absolute paths)
    train_image_paths = [data_root / img_path for img_path in train_df['image_path']]
    print(f"✓ Prepared {len(train_image_paths):,} image paths")
    print(f"  Example path: {train_image_paths[0]}")
    print()
    
    # Extract embeddings
    print(f"Extracting image embeddings (batch_size={batch_size})...")
    train_embeddings = encoder.encode_images(
        train_image_paths,
        batch_size=batch_size,
        show_progress=True,
        use_placeholder_for_missing=True,
    )
    print()
    
    # Save embeddings
    train_output_path = output_dir / "train_image_embeddings.npy"
    metadata = {
        'dataset': 'train',
        'model_name': model_name,
        'pretrained': pretrained,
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
    
    test_df = pd.read_csv(test_csv)
    print(f"Loaded {len(test_df):,} rows from test_v2.csv")
    
    # Get image paths
    test_image_paths = [data_root / img_path for img_path in test_df['image_path']]
    print(f"✓ Prepared {len(test_image_paths):,} image paths")
    print()
    
    # Extract embeddings
    print(f"Extracting image embeddings (batch_size={batch_size})...")
    test_embeddings = encoder.encode_images(
        test_image_paths,
        batch_size=batch_size,
        show_progress=True,
        use_placeholder_for_missing=True,
    )
    print()
    
    # Save embeddings
    test_output_path = output_dir / "test_image_embeddings.npy"
    metadata['dataset'] = 'test'
    metadata['n_samples'] = len(test_embeddings)
    encoder.save_embeddings(test_embeddings, test_output_path, metadata)
    print()
    
    # Summary
    print("=" * 80)
    print("IMAGE EMBEDDING EXTRACTION COMPLETE")
    print("=" * 80)
    print(f"Train embeddings: {train_embeddings.shape}")
    print(f"Test embeddings: {test_embeddings.shape}")
    print(f"Output directory: {output_dir}")
    print(f"\nFiles created:")
    print(f"  - train_image_embeddings.npy")
    print(f"  - train_image_embeddings.json")
    print(f"  - test_image_embeddings.npy")
    print(f"  - test_image_embeddings.json")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()


"""
Fuse text, image, and numeric embeddings into unified representation.
"""

import sys
from pathlib import Path
import numpy as np
import yaml
from datetime import datetime
import argparse

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.embeddings.fusion import MultimodalFusion


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Fuse embeddings with custom weights")
    parser.add_argument('--w-text', type=float, default=1.0, help='Text weight (default: 1.0)')
    parser.add_argument('--w-image', type=float, default=1.0, help='Image weight (default: 1.0)')
    parser.add_argument('--w-numeric', type=float, default=0.5, help='Numeric weight (default: 0.5)')
    parser.add_argument('--suffix', type=str, default='', help='Output suffix for experiment tracking')
    args = parser.parse_args()
    
    print("=" * 80)
    print("MULTIMODAL EMBEDDING FUSION")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Load config
    config_path = PROJECT_ROOT / "configs" / "base.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Paths
    emb_dir = PROJECT_ROOT / "artifacts/embeddings"
    text_dir = emb_dir / "text"
    image_dir = emb_dir / "image"
    numeric_dir = emb_dir / "numeric"
    output_dir = emb_dir / "fused"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Fusion config
    text_dim = config['embeddings']['text']['dim']
    image_dim = config['embeddings']['image']['dim']
    numeric_dim = config['embeddings']['numeric']['n_features']
    target_dim = config['embeddings']['numeric']['target_dim']
    
    # Fusion weights from arguments
    w_text = args.w_text
    w_image = args.w_image
    w_numeric = args.w_numeric
    
    print(f"Fusion Configuration:")
    print(f"  Text: {text_dim}-dim → {target_dim}-dim (weight={w_text})")
    print(f"  Image: {image_dim}-dim → {target_dim}-dim (weight={w_image})")
    print(f"  Numeric: {numeric_dim}-dim → {target_dim}-dim (weight={w_numeric})")
    print()
    
    # Initialize fusion
    fusion = MultimodalFusion(
        text_dim=text_dim,
        image_dim=image_dim,
        numeric_dim=numeric_dim,
        target_dim=target_dim,
        w_text=w_text,
        w_image=w_image,
        w_numeric=w_numeric,
    )
    print()
    
    # Process train dataset
    print("=" * 80)
    print("Fusing TRAIN embeddings")
    print("=" * 80)
    
    print("Loading train embeddings...")
    train_text = np.load(text_dir / "train_text_embeddings.npy")
    train_image = np.load(image_dir / "train_image_embeddings.npy")
    train_numeric = np.load(numeric_dir / "train_numeric_scaled.npy")
    
    print(f"✓ Text: {train_text.shape}")
    print(f"✓ Image: {train_image.shape}")
    print(f"✓ Numeric: {train_numeric.shape}")
    print()
    
    print("Fusing embeddings...")
    train_fused = fusion.fuse_batch(
        train_text,
        train_image,
        train_numeric,
        batch_size=10000,
        show_progress=True,
    )
    print(f"✓ Fused shape: {train_fused.shape}")
    print()
    
    # Validate fusion
    print("Validating fused embeddings...")
    norms = np.linalg.norm(train_fused, axis=1)
    print(f"  L2 norms: mean={norms.mean():.6f}, std={norms.std():.6f}")
    print(f"  Min/Max: {train_fused.min():.6f} / {train_fused.max():.6f}")
    print(f"  NaN count: {np.isnan(train_fused).sum()}")
    if abs(norms.mean() - 1.0) < 0.01:
        print("  ✓ Embeddings properly normalized")
    print()
    
    # Save train fused
    suffix_str = f"_{args.suffix}" if args.suffix else ""
    train_output_path = output_dir / f"train_fused_embeddings{suffix_str}.npy"
    np.save(train_output_path, train_fused)
    file_size_mb = train_output_path.stat().st_size / (1024 * 1024)
    print(f"✓ Saved train fused embeddings")
    print(f"  Path: {train_output_path}")
    print(f"  Shape: {train_fused.shape}")
    print(f"  Size: {file_size_mb:.1f} MB")
    print()
    
    # Process test dataset
    print("=" * 80)
    print("Fusing TEST embeddings")
    print("=" * 80)
    
    print("Loading test embeddings...")
    test_text = np.load(text_dir / "test_text_embeddings.npy")
    test_image = np.load(image_dir / "test_image_embeddings.npy")
    test_numeric = np.load(numeric_dir / "test_numeric_scaled.npy")
    
    print(f"✓ Text: {test_text.shape}")
    print(f"✓ Image: {test_image.shape}")
    print(f"✓ Numeric: {test_numeric.shape}")
    print()
    
    print("Fusing embeddings...")
    test_fused = fusion.fuse_batch(
        test_text,
        test_image,
        test_numeric,
        batch_size=10000,
        show_progress=True,
    )
    print(f"✓ Fused shape: {test_fused.shape}")
    print()
    
    # Validate fusion
    print("Validating fused embeddings...")
    norms = np.linalg.norm(test_fused, axis=1)
    print(f"  L2 norms: mean={norms.mean():.6f}, std={norms.std():.6f}")
    print(f"  Min/Max: {test_fused.min():.6f} / {test_fused.max():.6f}")
    print(f"  NaN count: {np.isnan(test_fused).sum()}")
    if abs(norms.mean() - 1.0) < 0.01:
        print("  ✓ Embeddings properly normalized")
    print()
    
    # Save test fused
    test_output_path = output_dir / f"test_fused_embeddings{suffix_str}.npy"
    np.save(test_output_path, test_fused)
    file_size_mb = test_output_path.stat().st_size / (1024 * 1024)
    print(f"✓ Saved test fused embeddings")
    print(f"  Path: {test_output_path}")
    print(f"  Shape: {test_fused.shape}")
    print(f"  Size: {file_size_mb:.1f} MB")
    print()
    
    # Save projections and config
    print("Saving projection matrices and fusion config...")
    fusion.save_projections(output_dir, suffix=args.suffix)
    print()
    
    # Summary
    print("=" * 80)
    print("FUSION COMPLETE")
    print("=" * 80)
    print(f"Fusion weights: text={w_text}, image={w_image}, numeric={w_numeric}")
    print(f"Train fused: {train_fused.shape}")
    print(f"Test fused: {test_fused.shape}")
    print(f"Output directory: {output_dir}")
    print(f"\nFiles created:")
    print(f"  - train_fused_embeddings{suffix_str}.npy ({train_fused.shape})")
    print(f"  - test_fused_embeddings{suffix_str}.npy ({test_fused.shape})")
    print(f"  - text_projection{suffix_str}.npy ({text_dim}, {target_dim})")
    print(f"  - numeric_projection{suffix_str}.npy ({numeric_dim}, {target_dim})")
    print(f"  - fusion_config{suffix_str}.json")
    print(f"\n✓ Ready for FAISS index building (Phase E next step)")
    print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)


if __name__ == "__main__":
    main()


"""
FAISS index building and management for similarity search.
"""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import json
from datetime import datetime

try:
    import faiss
except ImportError:
    print("⚠️  FAISS not installed. Install with: conda install -c conda-forge faiss-cpu")
    faiss = None


class FAISSIndexBuilder:
    """
    Builder for FAISS similarity search indexes.
    
    Uses IndexFlatIP (Inner Product) for exact search with L2-normalized vectors.
    Inner product on normalized vectors = cosine similarity.
    
    Usage:
        builder = FAISSIndexBuilder(dimension=512)
        builder.build(embeddings)
        builder.save("train_index.faiss")
    """
    
    def __init__(self, dimension: int = 512, metric: str = 'ip'):
        """
        Args:
            dimension: Embedding dimension
            metric: Distance metric ('ip' for inner product / cosine similarity)
        """
        if faiss is None:
            raise ImportError("FAISS not installed")
        
        self.dimension = dimension
        self.metric = metric
        self.index = None
        self.n_vectors = 0
        
        print(f"Initialized FAISSIndexBuilder:")
        print(f"  Dimension: {dimension}")
        print(f"  Metric: {metric} (inner product / cosine similarity)")
    
    def build(self, embeddings: np.ndarray):
        """
        Build FAISS index from embeddings.
        
        Args:
            embeddings: (N, dimension) array of L2-normalized embeddings
        """
        assert embeddings.shape[1] == self.dimension, \
            f"Embedding dimension {embeddings.shape[1]} doesn't match index dimension {self.dimension}"
        
        # Ensure float32 (FAISS requirement)
        embeddings = embeddings.astype(np.float32)
        
        # Create index
        if self.metric == 'ip':
            self.index = faiss.IndexFlatIP(self.dimension)
        elif self.metric == 'l2':
            self.index = faiss.IndexFlatL2(self.dimension)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
        
        # Add vectors
        print(f"Adding {len(embeddings):,} vectors to index...")
        self.index.add(embeddings)
        self.n_vectors = self.index.ntotal
        
        print(f"✓ Index built with {self.n_vectors:,} vectors")
        
        # Sanity check
        norms = np.linalg.norm(embeddings, axis=1)
        mean_norm = norms.mean()
        if abs(mean_norm - 1.0) > 0.1:
            print(f"⚠️  Warning: Mean L2 norm is {mean_norm:.3f}, expected ~1.0 for normalized vectors")
    
    def search(
        self,
        queries: np.ndarray,
        k: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Search for k nearest neighbors.
        
        Args:
            queries: (N, dimension) query embeddings
            k: Number of neighbors to retrieve
        
        Returns:
            distances: (N, k) cosine similarities (for IndexFlatIP)
            indices: (N, k) indices of nearest neighbors
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build() first.")
        
        # Ensure float32
        queries = queries.astype(np.float32)
        
        # Search
        distances, indices = self.index.search(queries, k)
        
        return distances, indices
    
    def save(self, save_path: Path, metadata: Optional[dict] = None):
        """
        Save index to disk.
        
        Args:
            save_path: Path to save index file (.faiss)
            metadata: Optional metadata dict
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build() first.")
        
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save index
        faiss.write_index(self.index, str(save_path))
        
        file_size_mb = save_path.stat().st_size / (1024 * 1024)
        print(f"✓ Saved index to {save_path}")
        print(f"  Vectors: {self.n_vectors:,}")
        print(f"  Size: {file_size_mb:.1f} MB")
        
        # Save metadata
        if metadata is None:
            metadata = {}
        
        metadata.update({
            'dimension': self.dimension,
            'metric': self.metric,
            'n_vectors': self.n_vectors,
            'index_type': 'IndexFlatIP' if self.metric == 'ip' else 'IndexFlatL2',
            'created_at': datetime.now().isoformat(),
        })
        
        meta_path = save_path.with_suffix('.json')
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ Saved metadata to {meta_path}")
    
    @staticmethod
    def load(load_path: Path) -> 'FAISSIndexBuilder':
        """
        Load index from disk.
        
        Args:
            load_path: Path to index file (.faiss)
        
        Returns:
            builder: FAISSIndexBuilder with loaded index
        """
        if faiss is None:
            raise ImportError("FAISS not installed")
        
        load_path = Path(load_path)
        
        # Load index
        index = faiss.read_index(str(load_path))
        
        # Create builder
        dimension = index.d
        metric = 'ip' if isinstance(index, faiss.IndexFlatIP) else 'l2'
        
        builder = FAISSIndexBuilder.__new__(FAISSIndexBuilder)
        builder.dimension = dimension
        builder.metric = metric
        builder.index = index
        builder.n_vectors = index.ntotal
        
        print(f"✓ Loaded index from {load_path}")
        print(f"  Dimension: {dimension}")
        print(f"  Vectors: {builder.n_vectors:,}")
        print(f"  Metric: {metric}")
        
        # Load metadata if exists
        meta_path = load_path.with_suffix('.json')
        if meta_path.exists():
            with open(meta_path) as f:
                metadata = json.load(f)
            print(f"✓ Loaded metadata from {meta_path}")
        
        return builder
    
    def get_info(self) -> dict:
        """Get index information."""
        return {
            'dimension': self.dimension,
            'metric': self.metric,
            'n_vectors': self.n_vectors,
            'is_built': self.index is not None,
        }


def build_fold_indexes(
    embeddings: np.ndarray,
    fold_assignments: np.ndarray,
    n_folds: int,
    output_dir: Path,
    dimension: int = 512,
) -> dict:
    """
    Build FAISS indexes for each fold (for out-of-fold validation).
    
    For each fold:
        - Train index: all samples EXCEPT fold samples (used to predict fold)
        - Validation samples: fold samples (to be predicted)
    
    Args:
        embeddings: (N, dimension) fused embeddings
        fold_assignments: (N,) array of fold assignments (0 to n_folds-1)
        n_folds: Number of folds
        output_dir: Directory to save indexes
        dimension: Embedding dimension
    
    Returns:
        index_paths: Dict mapping fold to index path
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    index_paths = {}
    
    print(f"\n{'='*70}")
    print(f"Building {n_folds} fold-specific indexes")
    print(f"{'='*70}")
    
    for fold in range(n_folds):
        print(f"\n--- Fold {fold} ---")
        
        # Train mask: all samples EXCEPT this fold
        train_mask = fold_assignments != fold
        fold_embeddings = embeddings[train_mask]
        
        n_train = train_mask.sum()
        n_val = (~train_mask).sum()
        
        print(f"Train samples: {n_train:,} ({100*n_train/len(embeddings):.1f}%)")
        print(f"Val samples: {n_val:,} ({100*n_val/len(embeddings):.1f}%)")
        
        # Build index
        builder = FAISSIndexBuilder(dimension=dimension, metric='ip')
        builder.build(fold_embeddings)
        
        # Save index
        index_path = output_dir / f"fold_{fold}_train.faiss"
        metadata = {
            'fold': fold,
            'n_train': int(n_train),
            'n_val': int(n_val),
            'purpose': f'Predict fold {fold} validation samples',
        }
        builder.save(index_path, metadata)
        
        index_paths[fold] = index_path
    
    print(f"\n{'='*70}")
    print(f"✓ Built {n_folds} fold indexes")
    print(f"{'='*70}")
    
    return index_paths


def build_full_train_index(
    embeddings: np.ndarray,
    output_path: Path,
    dimension: int = 512,
):
    """
    Build FAISS index on full training set (for test predictions).
    
    Args:
        embeddings: (N, dimension) fused embeddings (full train set)
        output_path: Path to save index
        dimension: Embedding dimension
    """
    print(f"\n{'='*70}")
    print(f"Building full train index")
    print(f"{'='*70}")
    
    print(f"Train samples: {len(embeddings):,}")
    
    # Build index
    builder = FAISSIndexBuilder(dimension=dimension, metric='ip')
    builder.build(embeddings)
    
    # Save index
    metadata = {
        'n_samples': len(embeddings),
        'purpose': 'Predict test set using all training data',
    }
    builder.save(output_path, metadata)
    
    print(f"\n{'='*70}")
    print(f"✓ Built full train index")
    print(f"{'='*70}")


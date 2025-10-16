"""
Text embedding extraction using sentence-transformers.
Model: BAAI/bge-base-en-v1.5 (Apache 2.0 license, 109M params, 384-dim)
"""

from pathlib import Path
from typing import List, Optional
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class TextEncoder:
    """
    Wrapper for BGE text encoder.
    
    Usage:
        encoder = TextEncoder(model_name='BAAI/bge-base-en-v1.5')
        embeddings = encoder.encode(texts, batch_size=64)
    """
    
    def __init__(
        self,
        model_name: str = 'BAAI/bge-base-en-v1.5',
        device: Optional[str] = None,
        normalize: bool = True,
    ):
        """
        Args:
            model_name: HuggingFace model identifier
            device: 'cuda', 'cpu', or None (auto-detect)
            normalize: Whether to L2-normalize embeddings
        """
        self.model_name = model_name
        self.normalize = normalize
        
        # Auto-detect device
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        print(f"Loading text encoder: {model_name}")
        print(f"Device: {self.device}")
        
        # Load model
        self.model = SentenceTransformer(model_name, device=self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        print(f"✓ Text encoder loaded (dim={self.embedding_dim})")
    
    def encode(
        self,
        texts: List[str],
        batch_size: int = 64,
        show_progress: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of texts into embeddings.
        
        Args:
            texts: List of text strings to encode
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            convert_to_numpy: Return numpy array (vs torch tensor)
        
        Returns:
            embeddings: (N, embedding_dim) array of embeddings
        """
        # Handle empty/None texts
        processed_texts = []
        for text in texts:
            if text is None or (isinstance(text, str) and len(text.strip()) == 0):
                processed_texts.append("[EMPTY]")
            else:
                processed_texts.append(str(text))
        
        # Encode
        embeddings = self.model.encode(
            processed_texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize,
            convert_to_numpy=convert_to_numpy,
            device=self.device,
        )
        
        return embeddings
    
    def encode_batch_generator(
        self,
        texts: List[str],
        batch_size: int = 64,
    ):
        """
        Generator that yields embeddings in batches.
        Useful for very large datasets.
        
        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
        
        Yields:
            (batch_embeddings, start_idx, end_idx)
        """
        n_texts = len(texts)
        
        for start_idx in range(0, n_texts, batch_size):
            end_idx = min(start_idx + batch_size, n_texts)
            batch_texts = texts[start_idx:end_idx]
            
            batch_embeddings = self.encode(
                batch_texts,
                batch_size=batch_size,
                show_progress=False,
                convert_to_numpy=True,
            )
            
            yield batch_embeddings, start_idx, end_idx
    
    def save_embeddings(
        self,
        embeddings: np.ndarray,
        save_path: Path,
        metadata: Optional[dict] = None,
    ):
        """
        Save embeddings to disk in .npy format.
        
        Args:
            embeddings: (N, dim) numpy array
            save_path: Path to save file (.npy)
            metadata: Optional metadata dict (saved as .json)
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save embeddings
        np.save(save_path, embeddings)
        print(f"✓ Saved embeddings to {save_path}")
        print(f"  Shape: {embeddings.shape}")
        print(f"  Dtype: {embeddings.dtype}")
        print(f"  Size: {embeddings.nbytes / 1024 / 1024:.1f} MB")
        
        # Save metadata if provided
        if metadata is not None:
            import json
            meta_path = save_path.with_suffix('.json')
            with open(meta_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"✓ Saved metadata to {meta_path}")
    
    @staticmethod
    def load_embeddings(load_path: Path) -> np.ndarray:
        """Load embeddings from .npy file."""
        return np.load(load_path)
    
    def get_info(self) -> dict:
        """Get encoder information."""
        return {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'device': self.device,
            'normalize': self.normalize,
            'license': 'Apache-2.0',
        }


def prepare_catalog_text(
    item_name: Optional[str],
    bullet_points: Optional[str],
    product_description: Optional[str],
) -> str:
    """
    Combine catalog fields into a single text string for embedding.
    
    Args:
        item_name: Product title
        bullet_points: Bullet point features
        product_description: Product description
    
    Returns:
        Combined text string
    """
    parts = []
    
    if item_name and isinstance(item_name, str) and len(item_name.strip()) > 0:
        parts.append(item_name.strip())
    
    if bullet_points and isinstance(bullet_points, str) and len(bullet_points.strip()) > 0:
        parts.append(bullet_points.strip())
    
    if product_description and isinstance(product_description, str) and len(product_description.strip()) > 0:
        parts.append(product_description.strip())
    
    # Join with newline
    combined = "\n".join(parts)
    
    # Fallback for empty products
    if len(combined.strip()) == 0:
        combined = "[NO CATALOG CONTENT]"
    
    return combined


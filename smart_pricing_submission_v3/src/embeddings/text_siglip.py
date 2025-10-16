"""
SigLIP text encoder for product catalog embeddings.
Uses google/siglip-large-patch16-384 text encoder (336M params, 1024-dim).
"""

from pathlib import Path
from typing import List, Optional
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor
from tqdm import tqdm


class SigLIPTextEncoder:
    """
    SigLIP text encoder for product catalogs.
    
    Features:
        - Pre-aligned with SigLIP image encoder
        - 336M parameters
        - 1024-dim L2-normalized embeddings
        - Handles batch processing with progress bar
    """
    
    def __init__(
        self,
        model_name: str = "google/siglip-large-patch16-384",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize SigLIP text encoder.
        
        Args:
            model_name: HuggingFace model name
            device: Device to run on ('cuda' or 'cpu')
        """
        self.model_name = model_name
        self.device = device
        
        print(f"Loading SigLIP text encoder: {model_name}")
        print(f"Device: {device}")
        
        # Load model and processor
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        
        # Set to eval mode
        self.model.eval()
        
        # Get embedding dimension
        with torch.no_grad():
            dummy_input = self.processor(text=["test"], return_tensors="pt", padding=True)
            dummy_input = {k: v.to(device) for k, v in dummy_input.items()}
            dummy_output = self.model.get_text_features(**dummy_input)
            self.embedding_dim = dummy_output.shape[1]
        
        print(f"✓ Text encoder loaded: {self.embedding_dim}-dim embeddings")
        print(f"  Parameters: {sum(p.numel() for p in self.model.text_model.parameters()):,}")
    
    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Encode texts to embeddings.
        
        Args:
            texts: List of text strings
            batch_size: Batch size for processing
            show_progress: Show progress bar
            normalize: L2 normalize embeddings
        
        Returns:
            embeddings: (N, 1024) numpy array, L2-normalized if normalize=True
        """
        n_samples = len(texts)
        embeddings = np.zeros((n_samples, self.embedding_dim), dtype=np.float32)
        
        # Process in batches
        iterator = range(0, n_samples, batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Encoding texts", total=(n_samples + batch_size - 1) // batch_size)
        
        with torch.no_grad():
            for start_idx in iterator:
                end_idx = min(start_idx + batch_size, n_samples)
                batch_texts = texts[start_idx:end_idx]
                
                # Tokenize
                inputs = self.processor(
                    text=batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Get features
                features = self.model.get_text_features(**inputs)
                
                # Normalize if requested
                if normalize:
                    features = F.normalize(features, p=2, dim=-1)
                
                # Convert to numpy
                embeddings[start_idx:end_idx] = features.cpu().numpy()
        
        return embeddings
    
    def encode_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """
        Encode single text (convenience method).
        
        Args:
            text: Single text string
            normalize: L2 normalize embedding
        
        Returns:
            embedding: (1024,) numpy array
        """
        return self.encode([text], batch_size=1, show_progress=False, normalize=normalize)[0]
    
    def get_info(self) -> dict:
        """Get encoder information."""
        return {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'device': str(self.device),
            'parameters': sum(p.numel() for p in self.model.text_model.parameters()),
        }


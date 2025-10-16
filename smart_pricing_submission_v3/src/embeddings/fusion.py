"""
Multimodal fusion: Combine text, image, and numeric embeddings.
Projects all modalities to common dimension (512) and fuses with weighted sum.
"""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import json


class LinearProjection(nn.Module):
    """
    Simple linear projection layer to map embeddings to target dimension.
    """
    
    def __init__(self, input_dim: int, output_dim: int, bias: bool = False):
        """
        Args:
            input_dim: Input embedding dimension
            output_dim: Target embedding dimension
            bias: Whether to include bias term
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.linear = nn.Linear(input_dim, output_dim, bias=bias)
        
        # Initialize with orthogonal matrix for better conditioning
        nn.init.orthogonal_(self.linear.weight)
        if bias:
            nn.init.zeros_(self.linear.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project embeddings."""
        return self.linear(x)
    
    def numpy_forward(self, x: np.ndarray) -> np.ndarray:
        """Project numpy arrays without gradients."""
        with torch.no_grad():
            x_tensor = torch.from_numpy(x).float()
            output = self.forward(x_tensor)
            return output.numpy()


class MultimodalFusion:
    """
    Fuse text, image, and numeric embeddings into unified representation.
    
    Pipeline:
        1. Project text (384→512) and numeric (29→512)
        2. L2 normalize each modality
        3. Weighted sum: w_text * text + w_image * image + w_numeric * numeric
        4. Final L2 normalization
    
    Usage:
        fusion = MultimodalFusion(
            text_dim=384, 
            image_dim=512, 
            numeric_dim=29,
            target_dim=512
        )
        fused = fusion.fuse(text_emb, image_emb, numeric_emb)
    """
    
    def __init__(
        self,
        text_dim: int = 384,
        image_dim: int = 512,
        numeric_dim: int = 29,
        target_dim: int = 512,
        w_text: float = 1.0,
        w_image: float = 1.0,
        w_numeric: float = 0.5,
    ):
        """
        Args:
            text_dim: Text embedding dimension
            image_dim: Image embedding dimension
            numeric_dim: Numeric feature dimension
            target_dim: Target fused dimension
            w_text: Weight for text modality
            w_image: Weight for image modality
            w_numeric: Weight for numeric modality
        """
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.numeric_dim = numeric_dim
        self.target_dim = target_dim
        
        # Fusion weights
        self.w_text = w_text
        self.w_image = w_image
        self.w_numeric = w_numeric
        
        # Create projection layers
        print(f"Initializing MultimodalFusion:")
        print(f"  Text: {text_dim} → {target_dim}")
        print(f"  Image: {image_dim} → {target_dim}")
        print(f"  Numeric: {numeric_dim} → {target_dim}")
        print(f"  Weights: text={w_text}, image={w_image}, numeric={w_numeric}")
        
        # Text projection (only if dimensions don't match)
        if text_dim != target_dim:
            self.text_proj = LinearProjection(text_dim, target_dim)
            print(f"✓ Created text projection layer")
        else:
            self.text_proj = None
            print(f"✓ Text dimension matches target, no projection needed")
        
        # Image projection (only if dimensions don't match)
        if image_dim != target_dim:
            self.image_proj = LinearProjection(image_dim, target_dim)
            print(f"✓ Created image projection layer")
        else:
            self.image_proj = None
            print(f"✓ Image dimension matches target, no projection needed")
        
        # Numeric projection (almost always needed)
        self.numeric_proj = LinearProjection(numeric_dim, target_dim)
        print(f"✓ Created numeric projection layer")
    
    def _normalize(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        """L2 normalize along specified axis."""
        norms = np.linalg.norm(x, axis=axis, keepdims=True)
        # Avoid division by zero
        norms = np.maximum(norms, 1e-8)
        return x / norms
    
    def fuse(
        self,
        text_emb: np.ndarray,
        image_emb: np.ndarray,
        numeric_emb: np.ndarray,
        normalize_output: bool = True,
    ) -> np.ndarray:
        """
        Fuse text, image, and numeric embeddings.
        
        Args:
            text_emb: (N, text_dim) text embeddings
            image_emb: (N, image_dim) image embeddings
            numeric_emb: (N, numeric_dim) numeric features
            normalize_output: Whether to L2 normalize final output
        
        Returns:
            fused_emb: (N, target_dim) fused embeddings
        """
        n_samples = text_emb.shape[0]
        assert image_emb.shape[0] == n_samples, "Sample count mismatch"
        assert numeric_emb.shape[0] == n_samples, "Sample count mismatch"
        
        # Project to target dimension
        if self.text_proj is not None:
            text_projected = self.text_proj.numpy_forward(text_emb)
        else:
            text_projected = text_emb
        
        if self.image_proj is not None:
            image_projected = self.image_proj.numpy_forward(image_emb)
        else:
            image_projected = image_emb
        
        numeric_projected = self.numeric_proj.numpy_forward(numeric_emb)
        
        # L2 normalize each modality
        text_normed = self._normalize(text_projected)
        image_normed = self._normalize(image_projected)
        numeric_normed = self._normalize(numeric_projected)
        
        # Weighted fusion
        fused = (
            self.w_text * text_normed +
            self.w_image * image_normed +
            self.w_numeric * numeric_normed
        )
        
        # Final normalization
        if normalize_output:
            fused = self._normalize(fused)
        
        return fused.astype(np.float32)
    
    def fuse_batch(
        self,
        text_emb: np.ndarray,
        image_emb: np.ndarray,
        numeric_emb: np.ndarray,
        batch_size: int = 10000,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Fuse embeddings in batches (for large datasets).
        
        Args:
            text_emb: (N, text_dim) text embeddings
            image_emb: (N, image_dim) image embeddings
            numeric_emb: (N, numeric_dim) numeric features
            batch_size: Batch size for processing
            show_progress: Show progress bar
        
        Returns:
            fused_emb: (N, target_dim) fused embeddings
        """
        n_samples = text_emb.shape[0]
        fused_emb = np.zeros((n_samples, self.target_dim), dtype=np.float32)
        
        if show_progress:
            from tqdm import tqdm
            iterator = tqdm(range(0, n_samples, batch_size), desc="Fusing embeddings")
        else:
            iterator = range(0, n_samples, batch_size)
        
        for start_idx in iterator:
            end_idx = min(start_idx + batch_size, n_samples)
            
            batch_fused = self.fuse(
                text_emb[start_idx:end_idx],
                image_emb[start_idx:end_idx],
                numeric_emb[start_idx:end_idx],
                normalize_output=True,
            )
            
            fused_emb[start_idx:end_idx] = batch_fused
        
        return fused_emb
    
    def save_projections(self, save_dir: Path, suffix: str = ""):
        """
        Save projection matrices and fusion config.
        
        Args:
            save_dir: Directory to save projection files
            suffix: Optional suffix for filenames (for experiment tracking)
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        suffix_str = f"_{suffix}" if suffix else ""
        
        # Save text projection
        if self.text_proj is not None:
            text_weight = self.text_proj.linear.weight.detach().numpy()
            np.save(save_dir / f"text_projection{suffix_str}.npy", text_weight)
            print(f"✓ Saved text projection: {text_weight.shape}")
        
        # Save image projection
        if self.image_proj is not None:
            image_weight = self.image_proj.linear.weight.detach().numpy()
            np.save(save_dir / f"image_projection{suffix_str}.npy", image_weight)
            print(f"✓ Saved image projection: {image_weight.shape}")
        
        # Save numeric projection
        numeric_weight = self.numeric_proj.linear.weight.detach().numpy()
        np.save(save_dir / f"numeric_projection{suffix_str}.npy", numeric_weight)
        print(f"✓ Saved numeric projection: {numeric_weight.shape}")
        
        # Save fusion config
        config = {
            'text_dim': self.text_dim,
            'image_dim': self.image_dim,
            'numeric_dim': self.numeric_dim,
            'target_dim': self.target_dim,
            'w_text': self.w_text,
            'w_image': self.w_image,
            'w_numeric': self.w_numeric,
        }
        
        config_path = save_dir / f"fusion_config{suffix_str}.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"✓ Saved fusion config to {config_path}")
    
    @staticmethod
    def load_from_config(config_path: Path) -> 'MultimodalFusion':
        """Load fusion instance from saved config."""
        with open(config_path) as f:
            config = json.load(f)
        
        return MultimodalFusion(
            text_dim=config['text_dim'],
            image_dim=config['image_dim'],
            numeric_dim=config['numeric_dim'],
            target_dim=config['target_dim'],
            w_text=config['w_text'],
            w_image=config['w_image'],
            w_numeric=config['w_numeric'],
        )
    
    def get_info(self) -> dict:
        """Get fusion configuration info."""
        return {
            'text_dim': self.text_dim,
            'image_dim': self.image_dim,
            'numeric_dim': self.numeric_dim,
            'target_dim': self.target_dim,
            'weights': {
                'text': self.w_text,
                'image': self.w_image,
                'numeric': self.w_numeric,
            },
            'has_text_projection': self.text_proj is not None,
            'has_image_projection': self.image_proj is not None,
            'has_numeric_projection': True,
        }


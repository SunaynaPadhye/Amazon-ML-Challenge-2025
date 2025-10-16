"""
Learned multimodal fusion v3 for SigLIP embeddings.
Input: SigLIP text (1024) + SigLIP image (1024) + numeric (29) = 2077-dim
"""

from pathlib import Path
from typing import Optional, Tuple, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import json


class LearnedFusionMLP_v3(nn.Module):
    """
    Fusion MLP for SigLIP embeddings (v3).
    
    Architecture:
        Input: concat(text_1024, image_1024, numeric_29) = 2077-dim
        → Linear(2077 → 1536) + ReLU + Dropout(0.1)
        → Linear(1536 → 768) + ReLU + Dropout(0.1)
        → Linear(768 → 512) + ReLU + Dropout(0.1)
        → Linear(512 → 512) + L2 normalize
    
    Params: ~3.5M
    """
    
    def __init__(
        self,
        text_dim: int = 1024,      # SigLIP text
        image_dim: int = 1024,     # SigLIP image
        numeric_dim: int = 29,     # Numeric features
        target_dim: int = 512,     # Output dimension
        hidden_dims: list = [1536, 768, 512],
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.numeric_dim = numeric_dim
        self.target_dim = target_dim
        self.hidden_dims = hidden_dims
        
        # Input dimension
        self.input_dim = text_dim + image_dim + numeric_dim  # 2077
        
        # MLP layers
        self.fc1 = nn.Linear(self.input_dim, hidden_dims[0])    # 2077 → 1536
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])     # 1536 → 768
        self.fc3 = nn.Linear(hidden_dims[1], hidden_dims[2])     # 768 → 512
        self.fc4 = nn.Linear(hidden_dims[2], target_dim)         # 512 → 512
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with Xavier uniform."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(
        self,
        text_emb: torch.Tensor,
        image_emb: torch.Tensor,
        numeric_emb: torch.Tensor,
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            text_emb: (B, 1024) SigLIP text embeddings
            image_emb: (B, 1024) SigLIP image embeddings
            numeric_emb: (B, 29) numeric features
            normalize: L2 normalize output
        
        Returns:
            fused_emb: (B, 512) fused embeddings
        """
        # Concatenate all modalities
        x = torch.cat([text_emb, image_emb, numeric_emb], dim=-1)  # (B, 2077)
        
        # Layer 1
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Layer 2
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Layer 3
        x = self.fc3(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        # Layer 4
        x = self.fc4(x)
        
        # L2 normalization
        if normalize:
            x = F.normalize(x, p=2, dim=-1)
        
        return x
    
    def get_config(self) -> Dict:
        """Get model configuration."""
        return {
            'text_dim': self.text_dim,
            'image_dim': self.image_dim,
            'numeric_dim': self.numeric_dim,
            'target_dim': self.target_dim,
            'hidden_dims': self.hidden_dims,
            'input_dim': self.input_dim,
        }


class PriceProximityLoss(nn.Module):
    """
    Loss that encourages products with similar prices to have similar embeddings.
    (Reused from v2)
    """
    
    def __init__(self, temperature: float = 10.0):
        super().__init__()
        self.temperature = temperature
    
    def forward(
        self,
        embeddings: torch.Tensor,
        prices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute price proximity loss.
        
        Args:
            embeddings: (B, dim) normalized embeddings
            prices: (B,) product prices (log-space recommended)
        
        Returns:
            loss: Scalar loss value
        """
        batch_size = embeddings.size(0)
        
        # Compute pairwise cosine similarities
        similarities = torch.mm(embeddings, embeddings.t())
        
        # Compute pairwise price differences
        price_diff = torch.abs(prices.unsqueeze(1) - prices.unsqueeze(0))
        
        # Target similarity based on price proximity
        target_similarity = torch.exp(-price_diff / self.temperature)
        
        # MSE loss (exclude diagonal)
        mask = ~torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
        
        loss = F.mse_loss(
            similarities[mask],
            target_similarity[mask],
        )
        
        return loss


class LearnedMultimodalFusion_v3:
    """
    Wrapper for v3 fusion (numpy interface).
    """
    
    def __init__(
        self,
        text_dim: int = 1024,
        image_dim: int = 1024,
        numeric_dim: int = 29,
        target_dim: int = 512,
        hidden_dims: list = [1536, 768, 512],
        dropout: float = 0.1,
        device: str = 'cpu',
    ):
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.numeric_dim = numeric_dim
        self.target_dim = target_dim
        self.device = device
        
        # Create model
        self.model = LearnedFusionMLP_v3(
            text_dim=text_dim,
            image_dim=image_dim,
            numeric_dim=numeric_dim,
            target_dim=target_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        ).to(device)
        
        self.model.eval()
        
        print(f"Initialized LearnedMultimodalFusion_v3:")
        print(f"  Text: {text_dim} dim (SigLIP)")
        print(f"  Image: {image_dim} dim (SigLIP)")
        print(f"  Numeric: {numeric_dim} dim")
        print(f"  → Target: {target_dim} dim")
        print(f"  MLP params: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def fuse(
        self,
        text_emb: np.ndarray,
        image_emb: np.ndarray,
        numeric_emb: np.ndarray,
    ) -> np.ndarray:
        """
        Fuse embeddings (numpy interface).
        
        Args:
            text_emb: (N, 1024)
            image_emb: (N, 1024)
            numeric_emb: (N, 29)
        
        Returns:
            fused_emb: (N, 512)
        """
        n_samples = text_emb.shape[0]
        
        # Convert to tensors
        text_tensor = torch.from_numpy(text_emb).float().to(self.device)
        image_tensor = torch.from_numpy(image_emb).float().to(self.device)
        numeric_tensor = torch.from_numpy(numeric_emb).float().to(self.device)
        
        # Forward pass
        with torch.no_grad():
            fused_tensor = self.model(
                text_tensor,
                image_tensor,
                numeric_tensor,
                normalize=True,
            )
        
        # Convert back to numpy
        fused_emb = fused_tensor.cpu().numpy().astype(np.float32)
        
        return fused_emb
    
    def fuse_batch(
        self,
        text_emb: np.ndarray,
        image_emb: np.ndarray,
        numeric_emb: np.ndarray,
        batch_size: int = 10000,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Fuse in batches."""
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
            )
            
            fused_emb[start_idx:end_idx] = batch_fused
        
        return fused_emb
    
    def load_model(self, model_path: Path):
        """Load trained model weights."""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded model from {model_path}")
            if 'epoch' in checkpoint:
                print(f"  Trained for {checkpoint['epoch']} epochs")
            if 'loss' in checkpoint:
                print(f"  Final loss: {checkpoint['loss']:.6f}")
        else:
            self.model.load_state_dict(checkpoint)
            print(f"✓ Loaded model from {model_path}")
        
        self.model.eval()
    
    def save_model(self, save_path: Path, metadata: Optional[Dict] = None):
        """Save model weights."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'config': self.model.get_config(),
        }
        
        if metadata is not None:
            checkpoint.update(metadata)
        
        torch.save(checkpoint, save_path)
        print(f"✓ Saved model to {save_path}")
    
    def get_info(self) -> Dict:
        """Get fusion configuration info."""
        config = self.model.get_config()
        config['device'] = str(self.device)
        config['num_parameters'] = sum(p.numel() for p in self.model.parameters())
        return config


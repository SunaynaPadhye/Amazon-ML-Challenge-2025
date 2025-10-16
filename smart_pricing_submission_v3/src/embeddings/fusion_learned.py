"""
Learned multimodal fusion using MLP with price proximity loss.
Train MLP to combine text, image, and numeric embeddings optimally.
"""

from pathlib import Path
from typing import Optional, Tuple, Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import json


class LearnedFusionMLP(nn.Module):
    """
    Multi-layer perceptron for learning optimal fusion of multimodal embeddings.
    
    Architecture:
        Input: concat(text_emb, image_emb, numeric_emb)
        → Linear(input_dim → hidden_dim) + ReLU + Dropout
        → Linear(hidden_dim → hidden_dim//2) + ReLU + Dropout
        → Linear(hidden_dim//2 → target_dim)
        → L2 normalize
    
    Training:
        - Price proximity loss: Products with similar prices get similar embeddings
        - Contrastive loss (optional): Same category → positive pairs
    """
    
    def __init__(
        self,
        text_dim: int = 768,
        image_dim: int = 512,
        numeric_dim: int = 29,
        target_dim: int = 512,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
    ):
        """
        Args:
            text_dim: Text embedding dimension (BGE-base: 768)
            image_dim: Image embedding dimension (ViT-B-16: 512)
            numeric_dim: Numeric feature dimension (29 features)
            target_dim: Target fused embedding dimension (512)
            hidden_dim: Hidden layer dimension (1024)
            dropout: Dropout probability
        """
        super().__init__()
        
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.numeric_dim = numeric_dim
        self.target_dim = target_dim
        self.hidden_dim = hidden_dim
        
        # Concatenated input dimension
        self.input_dim = text_dim + image_dim + numeric_dim
        
        # MLP layers
        self.fc1 = nn.Linear(self.input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, target_dim)
        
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
        Forward pass through fusion MLP.
        
        Args:
            text_emb: (B, text_dim) text embeddings
            image_emb: (B, image_dim) image embeddings
            numeric_emb: (B, numeric_dim) numeric features
            normalize: Whether to L2 normalize output
        
        Returns:
            fused_emb: (B, target_dim) fused embeddings
        """
        # Concatenate all modalities
        x = torch.cat([text_emb, image_emb, numeric_emb], dim=-1)
        
        # MLP layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.fc3(x)
        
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
            'hidden_dim': self.hidden_dim,
            'input_dim': self.input_dim,
        }


class PriceProximityLoss(nn.Module):
    """
    Loss that encourages products with similar prices to have similar embeddings.
    
    For a batch of products:
        - Compute pairwise price differences
        - Compute pairwise embedding cosine similarities
        - Target similarity = exp(-price_diff / temperature)
        - Minimize MSE between actual similarity and target similarity
    """
    
    def __init__(self, temperature: float = 10.0):
        """
        Args:
            temperature: Temperature for exponential decay (higher = more tolerance)
        """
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
        
        # Compute pairwise cosine similarities (embeddings are normalized)
        # similarities[i, j] = cosine_sim(emb_i, emb_j)
        similarities = torch.mm(embeddings, embeddings.t())  # (B, B)
        
        # Compute pairwise price differences
        # price_diff[i, j] = |price_i - price_j|
        price_diff = torch.abs(prices.unsqueeze(1) - prices.unsqueeze(0))  # (B, B)
        
        # Target similarity based on price proximity
        # Similar prices → high target similarity (close to 1)
        # Different prices → low target similarity (close to 0)
        target_similarity = torch.exp(-price_diff / self.temperature)
        
        # MSE loss between actual and target similarities
        # Exclude diagonal (self-similarity always 1.0)
        mask = ~torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)
        
        loss = F.mse_loss(
            similarities[mask],
            target_similarity[mask],
        )
        
        return loss


class LearnedMultimodalFusion:
    """
    Wrapper for learned fusion that provides numpy interface like original MultimodalFusion.
    
    Usage:
        # Initialize
        fusion = LearnedMultimodalFusion(
            text_dim=768,
            image_dim=512,
            numeric_dim=29,
            target_dim=512,
        )
        
        # Load trained weights
        fusion.load_model('path/to/fusion_mlp_learned.pt')
        
        # Fuse embeddings
        fused = fusion.fuse(text_emb, image_emb, numeric_emb)
    """
    
    def __init__(
        self,
        text_dim: int = 768,
        image_dim: int = 512,
        numeric_dim: int = 29,
        target_dim: int = 512,
        hidden_dim: int = 1024,
        dropout: float = 0.1,
        device: str = 'cpu',
    ):
        """
        Args:
            text_dim: Text embedding dimension
            image_dim: Image embedding dimension
            numeric_dim: Numeric feature dimension
            target_dim: Target fused dimension
            hidden_dim: MLP hidden dimension
            dropout: Dropout rate (used during training)
            device: Device to run model on ('cpu' or 'cuda')
        """
        self.text_dim = text_dim
        self.image_dim = image_dim
        self.numeric_dim = numeric_dim
        self.target_dim = target_dim
        self.device = device
        
        # Create model
        self.model = LearnedFusionMLP(
            text_dim=text_dim,
            image_dim=image_dim,
            numeric_dim=numeric_dim,
            target_dim=target_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)
        
        self.model.eval()  # Set to eval mode by default (no dropout)
        
        print(f"Initialized LearnedMultimodalFusion:")
        print(f"  Text: {text_dim} dim")
        print(f"  Image: {image_dim} dim")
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
        Fuse embeddings using learned MLP (numpy interface).
        
        Args:
            text_emb: (N, text_dim) text embeddings
            image_emb: (N, image_dim) image embeddings
            numeric_emb: (N, numeric_dim) numeric features
        
        Returns:
            fused_emb: (N, target_dim) fused embeddings
        """
        n_samples = text_emb.shape[0]
        assert image_emb.shape[0] == n_samples, "Sample count mismatch"
        assert numeric_emb.shape[0] == n_samples, "Sample count mismatch"
        
        # Convert to tensors
        text_tensor = torch.from_numpy(text_emb).float().to(self.device)
        image_tensor = torch.from_numpy(image_emb).float().to(self.device)
        numeric_tensor = torch.from_numpy(numeric_emb).float().to(self.device)
        
        # Forward pass (no gradients)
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
            )
            
            fused_emb[start_idx:end_idx] = batch_fused
        
        return fused_emb
    
    def load_model(self, model_path: Path):
        """
        Load trained model weights.
        
        Args:
            model_path: Path to saved model checkpoint (.pt file)
        """
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Load model state
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded model from {model_path}")
            
            # Print training info if available
            if 'epoch' in checkpoint:
                print(f"  Trained for {checkpoint['epoch']} epochs")
            if 'loss' in checkpoint:
                print(f"  Final loss: {checkpoint['loss']:.6f}")
        else:
            # Direct state dict
            self.model.load_state_dict(checkpoint)
            print(f"✓ Loaded model from {model_path}")
        
        self.model.eval()
    
    def save_model(self, save_path: Path, metadata: Optional[Dict] = None):
        """
        Save model weights.
        
        Args:
            save_path: Path to save model checkpoint
            metadata: Optional metadata to save with model
        """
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


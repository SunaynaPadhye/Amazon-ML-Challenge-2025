"""
Image embedding extraction using OpenCLIP.
Model: ViT-B-16 (MIT license, ~150M params, 512-dim)
"""

from pathlib import Path
from typing import List, Optional, Union
import numpy as np
import torch
from PIL import Image
import open_clip
from tqdm import tqdm


class ImageEncoder:
    """
    Wrapper for OpenCLIP image encoder.
    
    Usage:
        encoder = ImageEncoder(model_name='ViT-B-16', pretrained='openai')
        embeddings = encoder.encode_images(image_paths, batch_size=128)
    """
    
    def __init__(
        self,
        model_name: str = 'ViT-B-16',
        pretrained: str = 'openai',
        device: Optional[str] = None,
        normalize: bool = True,
    ):
        """
        Args:
            model_name: OpenCLIP model architecture
            pretrained: Pretrained weights ('openai', 'laion400m', etc.)
            device: 'cuda', 'cpu', or None (auto-detect)
            normalize: Whether to L2-normalize embeddings
        """
        self.model_name = model_name
        self.pretrained = pretrained
        self.normalize = normalize
        
        # Auto-detect device
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        
        print(f"Loading image encoder: {model_name} (pretrained={pretrained})")
        print(f"Device: {self.device}")
        
        # Load model
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device,
        )
        self.model.eval()  # Set to eval mode
        
        # Get embedding dimension
        with torch.no_grad():
            dummy_image = torch.zeros(1, 3, 224, 224).to(self.device)
            dummy_emb = self.model.encode_image(dummy_image)
            self.embedding_dim = dummy_emb.shape[-1]
        
        print(f"✓ Image encoder loaded (dim={self.embedding_dim})")
    
    def load_image(self, image_path: Union[str, Path]) -> Optional[Image.Image]:
        """
        Load and validate image.
        
        Args:
            image_path: Path to image file
        
        Returns:
            PIL Image or None if loading fails
        """
        try:
            img = Image.open(image_path).convert('RGB')
            return img
        except Exception as e:
            # Return None for missing/corrupt images
            return None
    
    def encode_images(
        self,
        image_paths: List[Union[str, Path]],
        batch_size: int = 128,
        show_progress: bool = True,
        use_placeholder_for_missing: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of images into embeddings.
        
        Args:
            image_paths: List of image file paths
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            use_placeholder_for_missing: Use zero vector for missing images
        
        Returns:
            embeddings: (N, embedding_dim) array of embeddings
        """
        n_images = len(image_paths)
        embeddings = np.zeros((n_images, self.embedding_dim), dtype=np.float32)
        missing_count = 0
        
        # Process in batches
        with torch.no_grad():
            pbar = tqdm(total=n_images, disable=not show_progress, desc="Encoding images")
            
            for start_idx in range(0, n_images, batch_size):
                end_idx = min(start_idx + batch_size, n_images)
                batch_paths = image_paths[start_idx:end_idx]
                
                # Load and preprocess images
                batch_images = []
                valid_indices = []
                
                for local_idx, img_path in enumerate(batch_paths):
                    img = self.load_image(img_path)
                    if img is not None:
                        batch_images.append(self.preprocess(img))
                        valid_indices.append(local_idx)
                    else:
                        missing_count += 1
                
                # Encode valid images
                if len(batch_images) > 0:
                    batch_tensor = torch.stack(batch_images).to(self.device)
                    batch_embeddings = self.model.encode_image(batch_tensor)
                    
                    # Normalize if requested
                    if self.normalize:
                        batch_embeddings = torch.nn.functional.normalize(batch_embeddings, dim=-1)
                    
                    # Convert to numpy
                    batch_embeddings_np = batch_embeddings.cpu().numpy()
                    
                    # Assign to correct positions
                    for i, local_idx in enumerate(valid_indices):
                        global_idx = start_idx + local_idx
                        embeddings[global_idx] = batch_embeddings_np[i]
                
                pbar.update(end_idx - start_idx)
            
            pbar.close()
        
        if missing_count > 0:
            print(f"⚠️  {missing_count} images missing/corrupt (using zero vectors)")
            if not use_placeholder_for_missing:
                print("   Note: Zero vectors may affect retrieval quality")
        
        return embeddings
    
    def encode_single_image(self, image_path: Union[str, Path]) -> Optional[np.ndarray]:
        """
        Encode a single image.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Embedding vector or None if image fails to load
        """
        img = self.load_image(image_path)
        if img is None:
            return None
        
        with torch.no_grad():
            img_tensor = self.preprocess(img).unsqueeze(0).to(self.device)
            embedding = self.model.encode_image(img_tensor)
            
            if self.normalize:
                embedding = torch.nn.functional.normalize(embedding, dim=-1)
            
            return embedding.cpu().numpy()[0]
    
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
            'pretrained': self.pretrained,
            'embedding_dim': self.embedding_dim,
            'device': self.device,
            'normalize': self.normalize,
            'license': 'MIT',
        }


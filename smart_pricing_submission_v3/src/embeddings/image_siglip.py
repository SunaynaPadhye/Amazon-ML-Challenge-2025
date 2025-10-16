"""
SigLIP image encoder for product images.
Uses google/siglip-large-patch16-384 image encoder (316M params, 1024-dim).
"""

from pathlib import Path
from typing import List, Optional, Union
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor
from PIL import Image
from tqdm import tqdm


class SigLIPImageEncoder:
    """
    SigLIP image encoder for product images.
    
    Features:
        - Pre-aligned with SigLIP text encoder
        - 316M parameters
        - 1024-dim L2-normalized embeddings
        - 384×384 input resolution
        - Handles missing images gracefully
    """
    
    def __init__(
        self,
        model_name: str = "google/siglip-large-patch16-384",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Initialize SigLIP image encoder.
        
        Args:
            model_name: HuggingFace model name
            device: Device to run on ('cuda' or 'cpu')
        """
        self.model_name = model_name
        self.device = device
        
        print(f"Loading SigLIP image encoder: {model_name}")
        print(f"Device: {device}")
        
        # Load model and processor
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        
        # Set to eval mode
        self.model.eval()
        
        # Get embedding dimension
        dummy_img = Image.new('RGB', (384, 384))
        with torch.no_grad():
            dummy_input = self.processor(images=dummy_img, return_tensors="pt")
            dummy_input = {k: v.to(device) for k, v in dummy_input.items()}
            dummy_output = self.model.get_image_features(**dummy_input)
            self.embedding_dim = dummy_output.shape[1]
        
        print(f"✓ Image encoder loaded: {self.embedding_dim}-dim embeddings")
        print(f"  Parameters: {sum(p.numel() for p in self.model.vision_model.parameters()):,}")
        print(f"  Input resolution: 384×384")
    
    def encode_images(
        self,
        image_paths: List[Union[str, Path]],
        batch_size: int = 64,
        show_progress: bool = True,
        normalize: bool = True,
        handle_missing: str = "zero",  # "zero" or "skip"
    ) -> np.ndarray:
        """
        Encode images to embeddings.
        
        Args:
            image_paths: List of image file paths
            batch_size: Batch size for processing
            show_progress: Show progress bar
            normalize: L2 normalize embeddings
            handle_missing: How to handle missing images ("zero" or "skip")
        
        Returns:
            embeddings: (N, 1024) numpy array, L2-normalized if normalize=True
        """
        n_samples = len(image_paths)
        embeddings = np.zeros((n_samples, self.embedding_dim), dtype=np.float32)
        
        # Process in batches
        iterator = range(0, n_samples, batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Encoding images", total=(n_samples + batch_size - 1) // batch_size)
        
        n_missing = 0
        
        with torch.no_grad():
            for start_idx in iterator:
                end_idx = min(start_idx + batch_size, n_samples)
                batch_paths = image_paths[start_idx:end_idx]
                
                # Load images
                batch_images = []
                valid_indices = []
                
                for i, img_path in enumerate(batch_paths):
                    try:
                        img = Image.open(img_path).convert('RGB')
                        batch_images.append(img)
                        valid_indices.append(i)
                    except Exception as e:
                        n_missing += 1
                        if handle_missing == "zero":
                            # Will be zero vector (already initialized)
                            pass
                        else:
                            raise ValueError(f"Missing image at {img_path}: {e}")
                
                # Process valid images
                if len(batch_images) > 0:
                    # Preprocess
                    inputs = self.processor(images=batch_images, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    
                    # Get features
                    features = self.model.get_image_features(**inputs)
                    
                    # Normalize if requested
                    if normalize:
                        features = F.normalize(features, p=2, dim=-1)
                    
                    # Place in correct positions
                    features_np = features.cpu().numpy()
                    for j, valid_idx in enumerate(valid_indices):
                        global_idx = start_idx + valid_idx
                        embeddings[global_idx] = features_np[j]
        
        if n_missing > 0:
            print(f"  ⚠ {n_missing}/{n_samples} images missing (using zero vectors)")
        
        return embeddings
    
    def encode_single(self, image_path: Union[str, Path], normalize: bool = True) -> np.ndarray:
        """
        Encode single image (convenience method).
        
        Args:
            image_path: Path to image file
            normalize: L2 normalize embedding
        
        Returns:
            embedding: (1024,) numpy array
        """
        return self.encode_images([image_path], batch_size=1, show_progress=False, normalize=normalize)[0]
    
    def get_info(self) -> dict:
        """Get encoder information."""
        return {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'device': str(self.device),
            'parameters': sum(p.numel() for p in self.model.vision_model.parameters()),
        }


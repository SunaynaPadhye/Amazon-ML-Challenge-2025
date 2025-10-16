"""
K-Nearest Neighbors price prediction using FAISS similarity search.
"""

from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np
import pandas as pd

try:
    import faiss
except ImportError:
    faiss = None


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Compute softmax with temperature scaling.
    
    Args:
        x: Input array (similarities)
        temperature: Temperature parameter (higher = more uniform weights)
    
    Returns:
        Softmax weights (sum to 1.0)
    """
    x_scaled = x / temperature
    # Numerical stability: subtract max
    x_scaled = x_scaled - np.max(x_scaled, axis=-1, keepdims=True)
    exp_x = np.exp(x_scaled)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


class KNNRegressor:
    """
    K-Nearest Neighbors regressor using FAISS for similarity search.
    
    Predicts prices via weighted average of k nearest neighbors.
    Weights are computed via softmax of cosine similarities.
    
    Usage:
        regressor = KNNRegressor(k=50, alpha=5.0)
        regressor.fit(index, train_prices)
        predictions = regressor.predict(query_embeddings)
    """
    
    def __init__(
        self,
        k: int = 50,
        alpha: float = 5.0,
        use_log_space: bool = True,
        unit_family_filter: bool = False,
    ):
        """
        Args:
            k: Number of neighbors to retrieve
            alpha: Temperature parameter (higher = more weight on top neighbors)
            use_log_space: Predict in log-space (better for SMAPE)
            unit_family_filter: Filter neighbors by unit family
        """
        self.k = k
        self.alpha = alpha
        self.use_log_space = use_log_space
        self.unit_family_filter = unit_family_filter
        
        self.index = None
        self.train_prices = None
        self.train_unit_families = None
        
        print(f"Initialized KNNRegressor:")
        print(f"  k: {k}")
        print(f"  alpha: {alpha}")
        print(f"  use_log_space: {use_log_space}")
        print(f"  unit_family_filter: {unit_family_filter}")
    
    def fit(
        self,
        index_path: Path,
        train_prices: np.ndarray,
        train_unit_families: Optional[np.ndarray] = None,
    ):
        """
        Fit regressor with FAISS index and training prices.
        
        Args:
            index_path: Path to FAISS index file
            train_prices: (N,) array of training prices
            train_unit_families: (N,) array of unit families (for filtering)
        """
        if faiss is None:
            raise ImportError("FAISS not installed")
        
        # Load FAISS index
        print(f"Loading FAISS index from {index_path}...")
        self.index = faiss.read_index(str(index_path))
        print(f"✓ Loaded index with {self.index.ntotal:,} vectors")
        
        # Store prices
        self.train_prices = train_prices.astype(np.float32)
        
        # Store unit families if filtering enabled
        if self.unit_family_filter and train_unit_families is not None:
            self.train_unit_families = train_unit_families
            print(f"✓ Unit family filtering enabled")
        
        # Convert to log-space if requested
        if self.use_log_space:
            self.train_log_prices = np.log1p(self.train_prices)
            print(f"✓ Using log-space predictions")
        
        print(f"✓ Regressor fitted")
    
    def predict(
        self,
        query_embeddings: np.ndarray,
        query_unit_families: Optional[np.ndarray] = None,
        return_neighbors: bool = False,
    ) -> np.ndarray:
        """
        Predict prices for query embeddings.
        
        Args:
            query_embeddings: (N, dim) query embeddings
            query_unit_families: (N,) unit families for filtering
            return_neighbors: Whether to return neighbor info
        
        Returns:
            predictions: (N,) predicted prices
            (optional) neighbor_info: dict with neighbors, similarities, prices
        """
        if self.index is None:
            raise RuntimeError("Regressor not fitted. Call fit() first.")
        
        n_queries = len(query_embeddings)
        predictions = np.zeros(n_queries, dtype=np.float32)
        
        # Ensure float32
        query_embeddings = query_embeddings.astype(np.float32)
        
        # Search for neighbors
        similarities, neighbor_indices = self.index.search(query_embeddings, self.k)
        
        # Predict for each query
        for i in range(n_queries):
            # Get neighbor info
            neighbor_ids = neighbor_indices[i]
            neighbor_sims = similarities[i]
            
            # Filter by unit family if enabled
            if self.unit_family_filter and query_unit_families is not None:
                query_uf = query_unit_families[i]
                valid_mask = self.train_unit_families[neighbor_ids] == query_uf
                
                # If too few matches, use all neighbors
                if valid_mask.sum() < 10:
                    valid_mask = np.ones(len(neighbor_ids), dtype=bool)
                
                neighbor_ids = neighbor_ids[valid_mask]
                neighbor_sims = neighbor_sims[valid_mask]
            
            # Get neighbor prices
            if self.use_log_space:
                neighbor_values = self.train_log_prices[neighbor_ids]
            else:
                neighbor_values = self.train_prices[neighbor_ids]
            
            # Compute weights (softmax of similarities)
            weights = softmax(neighbor_sims, temperature=1.0/self.alpha)
            
            # Weighted average
            prediction = np.average(neighbor_values, weights=weights)
            
            # Convert back from log-space
            if self.use_log_space:
                prediction = np.expm1(prediction)
            
            predictions[i] = prediction
        
        if return_neighbors:
            neighbor_info = {
                'neighbor_indices': neighbor_indices,
                'similarities': similarities,
                'neighbor_prices': self.train_prices[neighbor_indices],
            }
            return predictions, neighbor_info
        
        return predictions
    
    def predict_single(
        self,
        query_embedding: np.ndarray,
        return_neighbors: bool = False,
    ) -> float:
        """
        Predict price for a single query.
        
        Args:
            query_embedding: (dim,) query embedding
            return_neighbors: Whether to return neighbor info
        
        Returns:
            prediction: Predicted price
        """
        query_embedding = query_embedding.reshape(1, -1)
        result = self.predict(query_embedding, return_neighbors=return_neighbors)
        
        if return_neighbors:
            prediction, neighbor_info = result
            return prediction[0], neighbor_info
        
        return result[0]
    
    def get_params(self) -> dict:
        """Get regressor parameters."""
        return {
            'k': self.k,
            'alpha': self.alpha,
            'use_log_space': self.use_log_space,
            'unit_family_filter': self.unit_family_filter,
        }


def predict_with_fold_index(
    fold: int,
    fold_index_path: Path,
    val_embeddings: np.ndarray,
    train_prices_all: np.ndarray,
    fold_assignments: np.ndarray,
    k: int = 50,
    alpha: float = 5.0,
) -> np.ndarray:
    """
    Predict validation prices for a specific fold.
    
    Args:
        fold: Fold number
        fold_index_path: Path to fold-specific FAISS index
        val_embeddings: Validation embeddings for this fold
        train_prices_all: All training prices (75k)
        fold_assignments: Fold assignments (75k)
        k: Number of neighbors
        alpha: Temperature parameter
    
    Returns:
        predictions: Predicted prices for validation samples
    """
    # Get train prices (exclude this fold)
    train_mask = fold_assignments != fold
    train_prices = train_prices_all[train_mask]
    
    # Create regressor
    regressor = KNNRegressor(k=k, alpha=alpha)
    regressor.fit(fold_index_path, train_prices)
    
    # Predict
    predictions = regressor.predict(val_embeddings)
    
    return predictions


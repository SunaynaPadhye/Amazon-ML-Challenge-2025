"""
Train learned fusion MLP on existing embeddings with price proximity loss.
Uses 5-fold GroupKFold cross-validation to prevent overfitting.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datetime import datetime
from tqdm import tqdm
import argparse

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.embeddings.fusion_learned import LearnedFusionMLP, PriceProximityLoss


class EmbeddingDataset(Dataset):
    """Dataset for loading embeddings and prices."""
    
    def __init__(
        self,
        text_embeddings: np.ndarray,
        image_embeddings: np.ndarray,
        numeric_features: np.ndarray,
        prices: np.ndarray,
    ):
        self.text_embeddings = torch.from_numpy(text_embeddings).float()
        self.image_embeddings = torch.from_numpy(image_embeddings).float()
        self.numeric_features = torch.from_numpy(numeric_features).float()
        self.prices = torch.from_numpy(prices).float()
        
        assert len(self.text_embeddings) == len(self.image_embeddings) == len(self.numeric_features) == len(self.prices)
    
    def __len__(self):
        return len(self.prices)
    
    def __getitem__(self, idx):
        return {
            'text': self.text_embeddings[idx],
            'image': self.image_embeddings[idx],
            'numeric': self.numeric_features[idx],
            'price': self.prices[idx],
        }


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int,
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        # Move to device
        text_emb = batch['text'].to(device)
        image_emb = batch['image'].to(device)
        numeric_emb = batch['numeric'].to(device)
        prices = batch['price'].to(device)
        
        # Forward pass
        fused_emb = model(text_emb, image_emb, numeric_emb, normalize=True)
        
        # Compute loss
        loss = criterion(fused_emb, prices)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Track loss
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / num_batches
    return avg_loss


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> float:
    """Validate on validation set."""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            # Move to device
            text_emb = batch['text'].to(device)
            image_emb = batch['image'].to(device)
            numeric_emb = batch['numeric'].to(device)
            prices = batch['price'].to(device)
            
            # Forward pass
            fused_emb = model(text_emb, image_emb, numeric_emb, normalize=True)
            
            # Compute loss
            loss = criterion(fused_emb, prices)
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description="Train learned fusion MLP")
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--temperature', type=float, default=10.0, help='Temperature for price proximity loss')
    parser.add_argument('--hidden-dim', type=int, default=1024, help='MLP hidden dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    parser.add_argument('--fold', type=int, default=None, help='Train on specific fold only (for debugging)')
    args = parser.parse_args()
    
    print("=" * 80)
    print("TRAINING LEARNED FUSION MLP")
    print("=" * 80)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print(f"Hyperparameters:")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Temperature: {args.temperature}")
    print(f"  Hidden dim: {args.hidden_dim}")
    print(f"  Dropout: {args.dropout}")
    print(f"  Device: {args.device}")
    print()
    
    # Check device
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠️  CUDA not available, falling back to CPU")
        device = 'cpu'
    print(f"Using device: {device}\n")
    
    # Paths
    train_csv_path = PROJECT_ROOT / "../DATA/Processed_data/train_v2.csv"
    text_emb_path = PROJECT_ROOT / "artifacts/embeddings/text/train_text_embeddings.npy"
    image_emb_path = PROJECT_ROOT / "artifacts/embeddings/image/train_image_embeddings.npy"
    numeric_emb_path = PROJECT_ROOT / "artifacts/embeddings/numeric/train_numeric_scaled.npy"
    splits_path = PROJECT_ROOT / "artifacts/splits/groupkfold_splits.parquet"
    model_save_dir = PROJECT_ROOT / "artifacts/models"
    model_save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("Loading data...")
    train_df = pd.read_csv(train_csv_path)
    train_prices = train_df['price'].values
    train_log_prices = np.log1p(train_prices)  # Use log prices for training
    print(f"✓ Loaded {len(train_df):,} train samples")
    print(f"  Price range: ${train_prices.min():.2f} - ${train_prices.max():.2f}")
    print(f"  Log price range: {train_log_prices.min():.3f} - {train_log_prices.max():.3f}")
    
    # Load embeddings
    print("\nLoading embeddings...")
    text_emb = np.load(text_emb_path)
    image_emb = np.load(image_emb_path)
    numeric_emb = np.load(numeric_emb_path)
    print(f"✓ Text embeddings: {text_emb.shape}")
    print(f"✓ Image embeddings: {image_emb.shape}")
    print(f"✓ Numeric features: {numeric_emb.shape}")
    
    # Get dimensions
    text_dim = text_emb.shape[1]
    image_dim = image_emb.shape[1]
    numeric_dim = numeric_emb.shape[1]
    target_dim = 512  # Same as baseline fusion
    
    # Load CV splits
    print("\nLoading CV splits...")
    splits_df = pd.read_parquet(splits_path)
    fold_assignments = splits_df['fold'].values
    n_folds = splits_df['fold'].nunique()
    print(f"✓ Loaded {n_folds}-fold splits")
    
    # Determine which folds to train
    if args.fold is not None:
        folds_to_train = [args.fold]
        print(f"⚠️  Training on fold {args.fold} only (debug mode)")
    else:
        folds_to_train = range(n_folds)
        print(f"Training on all {n_folds} folds")
    
    print()
    
    # Train on each fold
    fold_models = {}
    fold_losses = {}
    
    for fold in folds_to_train:
        print("=" * 80)
        print(f"FOLD {fold}")
        print("=" * 80)
        
        # Get fold masks
        val_mask = fold_assignments == fold
        train_mask = ~val_mask
        
        n_train = train_mask.sum()
        n_val = val_mask.sum()
        
        print(f"Train: {n_train:,} samples")
        print(f"Val: {n_val:,} samples\n")
        
        # Create datasets
        train_dataset = EmbeddingDataset(
            text_emb[train_mask],
            image_emb[train_mask],
            numeric_emb[train_mask],
            train_log_prices[train_mask],
        )
        
        val_dataset = EmbeddingDataset(
            text_emb[val_mask],
            image_emb[val_mask],
            numeric_emb[val_mask],
            train_log_prices[val_mask],
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,  # Set to 0 to avoid multiprocessing issues
            pin_memory=(device == 'cuda'),
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device == 'cuda'),
        )
        
        # Create model
        model = LearnedFusionMLP(
            text_dim=text_dim,
            image_dim=image_dim,
            numeric_dim=numeric_dim,
            target_dim=target_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        ).to(device)
        
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}\n")
        
        # Loss and optimizer
        criterion = PriceProximityLoss(temperature=args.temperature)
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=3,
            verbose=True,
        )
        
        # Training loop
        best_val_loss = float('inf')
        best_epoch = 0
        patience_counter = 0
        max_patience = 5
        
        print("Training...")
        for epoch in range(1, args.epochs + 1):
            # Train
            train_loss = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                epoch,
            )
            
            # Validate
            val_loss = validate(model, val_loader, criterion, device)
            
            # Update scheduler
            scheduler.step(val_loss)
            
            print(f"Epoch {epoch:2d}: Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                
                # Save best model for this fold
                fold_model_path = model_save_dir / f"fusion_mlp_learned_fold{fold}.pt"
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'config': model.get_config(),
                    'fold': fold,
                }, fold_model_path)
                print(f"  ✓ Saved best model (val_loss improved)")
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    print(f"  Early stopping at epoch {epoch} (best: epoch {best_epoch})")
                    break
        
        fold_models[fold] = fold_model_path
        fold_losses[fold] = best_val_loss
        
        print(f"\nFold {fold} complete!")
        print(f"  Best epoch: {best_epoch}")
        print(f"  Best val loss: {best_val_loss:.6f}\n")
    
    # Summary
    print("=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    print("Per-fold results:")
    for fold in folds_to_train:
        print(f"  Fold {fold}: Val Loss = {fold_losses[fold]:.6f}")
    
    if len(folds_to_train) > 1:
        avg_loss = np.mean(list(fold_losses.values()))
        std_loss = np.std(list(fold_losses.values()))
        print(f"\nAverage: {avg_loss:.6f} ± {std_loss:.6f}")
    
    print("\nModel checkpoints saved to:")
    for fold, path in fold_models.items():
        print(f"  Fold {fold}: {path}")
    
    # Save full model (trained on all folds)
    if len(folds_to_train) == n_folds:
        print("\nTraining final model on ALL data...")
        
        # Create full dataset
        full_dataset = EmbeddingDataset(
            text_emb,
            image_emb,
            numeric_emb,
            train_log_prices,
        )
        
        full_loader = DataLoader(
            full_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(device == 'cuda'),
        )
        
        # Create model
        final_model = LearnedFusionMLP(
            text_dim=text_dim,
            image_dim=image_dim,
            numeric_dim=numeric_dim,
            target_dim=target_dim,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        ).to(device)
        
        criterion = PriceProximityLoss(temperature=args.temperature)
        optimizer = optim.AdamW(final_model.parameters(), lr=args.lr, weight_decay=1e-5)
        
        # Train for fewer epochs (data already seen in folds)
        final_epochs = max(10, args.epochs // 2)
        print(f"Training for {final_epochs} epochs on full data...")
        
        for epoch in range(1, final_epochs + 1):
            train_loss = train_one_epoch(
                final_model,
                full_loader,
                criterion,
                optimizer,
                device,
                epoch,
            )
            print(f"Epoch {epoch:2d}: Loss = {train_loss:.6f}")
        
        # Save final model
        final_model_path = model_save_dir / "fusion_mlp_learned.pt"
        torch.save({
            'epoch': final_epochs,
            'model_state_dict': final_model.state_dict(),
            'loss': train_loss,
            'config': final_model.get_config(),
            'trained_on': 'full_dataset',
        }, final_model_path)
        
        print(f"\n✓ Saved final model to: {final_model_path}")
    
    print("\n🎉 Training complete!")


if __name__ == '__main__':
    main()


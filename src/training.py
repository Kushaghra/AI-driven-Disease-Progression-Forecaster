"""
Training utilities for disease progression models.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from typing import Dict, List, Tuple, Optional, Any
import wandb
from tqdm import tqdm

class DiseaseProgressionModule(pl.LightningModule):
    def __init__(self,
                model: nn.Module,
                learning_rate: float = 1e-3,
                weight_decay: float = 1e-5):
        """
        PyTorch Lightning module for training disease progression models.
        
        Args:
            model: Neural network model
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
        """
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Save hyperparameters
        self.save_hyperparameters(ignore=['model'])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.model(x)
    
    def training_step(self, batch: Tuple, batch_idx: int) -> Dict[str, torch.Tensor]:
        """
        Training step logic.
        
        Args:
            batch: Input batch
            batch_idx: Batch index
            
        Returns:
            Dictionary containing loss and metrics
        """
        sequences, lengths, targets = batch
        
        # Create padding mask
        padding_mask = create_padding_mask(sequences, lengths)
        
        # Forward pass
        outputs = self.model(sequences, src_key_padding_mask=padding_mask)
        loss = self.criterion(outputs, targets)
        
        # Calculate accuracy
        preds = torch.argmax(outputs, dim=1)
        acc = (preds == targets).float().mean()
        
        # Log metrics
        self.log('train_loss', loss, prog_bar=True)
        self.log('train_acc', acc, prog_bar=True)
        
        return {'loss': loss, 'acc': acc}
    
    def validation_step(self, batch: Tuple, batch_idx: int) -> Dict[str, torch.Tensor]:
        """
        Validation step logic.
        
        Args:
            batch: Input batch
            batch_idx: Batch index
            
        Returns:
            Dictionary containing loss and metrics
        """
        sequences, lengths, targets = batch
        
        # Create padding mask
        padding_mask = create_padding_mask(sequences, lengths)
        
        # Forward pass
        outputs = self.model(sequences, src_key_padding_mask=padding_mask)
        loss = self.criterion(outputs, targets)
        
        # Calculate accuracy
        preds = torch.argmax(outputs, dim=1)
        acc = (preds == targets).float().mean()
        
        # Log metrics
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', acc, prog_bar=True)
        
        return {'val_loss': loss, 'val_acc': acc}
    
    def configure_optimizers(self) -> Dict[str, Any]:
        """
        Configure optimizer and learning rate scheduler.
        
        Returns:
            Dictionary containing optimizer configuration
        """
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.1,
            patience=10
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_loss'
            }
        }

def create_padding_mask(sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """
    Create padding mask for transformer model.
    
    Args:
        sequences: Input sequences (batch_size, seq_len, features)
        lengths: Sequence lengths
        
    Returns:
        Boolean mask tensor
    """
    batch_size, seq_len = sequences.shape[:2]
    mask = torch.arange(seq_len).expand(batch_size, seq_len) >= lengths.unsqueeze(1)
    return mask

class ModelTrainer:
    def __init__(self,
                model: nn.Module,
                train_loader: DataLoader,
                val_loader: DataLoader,
                learning_rate: float = 1e-3,
                weight_decay: float = 1e-5,
                max_epochs: int = 100,
                patience: int = 10,
                use_wandb: bool = True):
        """
        Trainer class for managing model training.
        
        Args:
            model: Neural network model
            train_loader: Training data loader
            val_loader: Validation data loader
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
            max_epochs: Maximum number of epochs
            patience: Patience for early stopping
            use_wandb: Whether to use Weights & Biases for logging
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.use_wandb = use_wandb
        
        # Initialize Lightning module
        self.module = DiseaseProgressionModule(
            model,
            learning_rate,
            weight_decay
        )
        
        # Initialize trainer
        self.trainer = pl.Trainer(
            max_epochs=max_epochs,
            callbacks=[
                pl.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=patience,
                    mode='min'
                ),
                pl.callbacks.ModelCheckpoint(
                    monitor='val_loss',
                    dirpath='checkpoints',
                    filename='model-{epoch:02d}-{val_loss:.2f}',
                    save_top_k=3,
                    mode='min'
                )
            ],
            logger=pl.loggers.WandbLogger() if use_wandb else True,
            accelerator='auto'
        )
    
    def train(self) -> None:
        """Train the model"""
        self.trainer.fit(
            self.module,
            self.train_loader,
            self.val_loader
        )
    
    def load_best_model(self) -> None:
        """Load the best checkpoint based on validation loss"""
        best_model_path = self.trainer.checkpoint_callback.best_model_path
        self.module = DiseaseProgressionModule.load_from_checkpoint(
            best_model_path,
            model=self.model
        )
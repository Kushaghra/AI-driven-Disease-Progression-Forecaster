"""
Implementation of the temporal disease progression models.
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Tuple, Optional

class TemporalEncoder(nn.Module):
    def __init__(self, 
                 input_size: int,
                 hidden_size: int,
                 num_layers: int = 2,
                 dropout: float = 0.1):
        """
        Temporal encoder using GRU for processing patient time series data.
        
        Args:
            input_size: Number of input features
            hidden_size: Size of the hidden state
            num_layers: Number of GRU layers
            dropout: Dropout probability
        """
        super().__init__()
        
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the encoder.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            lengths: Sequence lengths
            
        Returns:
            Encoded sequences and final hidden state
        """
        # Pack padded sequences
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # Process through GRU
        output, hidden = self.gru(packed)
        
        # Unpack output
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        
        return output, hidden

class DiseaseProgressionModel(pl.LightningModule):
    def __init__(self,
                 input_size: int,
                 hidden_size: int,
                 num_stages: int,
                 learning_rate: float = 1e-3):
        """
        Main model for disease progression prediction.
        
        Args:
            input_size: Number of input features
            hidden_size: Size of the hidden state
            num_stages: Number of disease stages to predict
            learning_rate: Learning rate for optimization
        """
        super().__init__()
        
        self.save_hyperparameters()
        
        # Temporal encoder
        self.encoder = TemporalEncoder(input_size, hidden_size)
        
        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, num_stages)
        )
        
    def forward(self, 
                x: torch.Tensor, 
                lengths: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            lengths: Sequence lengths
            
        Returns:
            Predicted disease stages
        """
        # Encode temporal sequence
        _, hidden = self.encoder(x, lengths)
        
        # Use last hidden state for prediction
        hidden = hidden[-1]  # Take last layer's hidden state
        
        # Predict disease stage
        stage_logits = self.predictor(hidden)
        
        return stage_logits
    
    def training_step(self, batch, batch_idx):
        """Training step logic"""
        x, lengths, y = batch
        y_pred = self(x, lengths)
        loss = nn.CrossEntropyLoss()(y_pred, y)
        self.log('train_loss', loss)
        return loss
    
    def configure_optimizers(self):
        """Configure optimizer"""
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
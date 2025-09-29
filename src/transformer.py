"""
Implementation of the Transformer model for disease progression prediction.
"""
import torch
import torch.nn as nn
import math
from typing import Optional, Tuple

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Positional encoding for Transformer model.
        
        Args:
            d_model: Embedding dimension
            max_len: Maximum sequence length
        """
        super().__init__()
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (seq_len, batch_size, embedding_dim)
        
        Returns:
            Output tensor with positional encoding added
        """
        return x + self.pe[:x.size(0)]

class TransformerModel(nn.Module):
    def __init__(self,
                input_dim: int,
                d_model: int,
                nhead: int,
                num_layers: int,
                dim_feedforward: int,
                num_classes: int,
                dropout: float = 0.1,
                max_len: int = 5000):
        """
        Transformer model for disease progression prediction.
        
        Args:
            input_dim: Number of input features
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Dimension of feedforward network
            num_classes: Number of output classes (disease stages)
            dropout: Dropout probability
            max_len: Maximum sequence length
        """
        super().__init__()
        
        self.model_type = 'Transformer'
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layers,
            num_layers=num_layers
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )
        
        self.d_model = d_model
        self.init_weights()
        
    def init_weights(self) -> None:
        """Initialize model weights."""
        initrange = 0.1
        self.input_projection.weight.data.uniform_(-initrange, initrange)
        
    def forward(self,
               src: torch.Tensor,
               src_mask: Optional[torch.Tensor] = None,
               src_key_padding_mask: Optional[torch.Tensor] = None
               ) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            src: Source sequence (batch_size, seq_len, input_dim)
            src_mask: Mask for source sequence
            src_key_padding_mask: Padding mask for source sequence
            
        Returns:
            Output tensor with predictions
        """
        # Project input to d_model dimensions
        src = self.input_projection(src) * math.sqrt(self.d_model)
        
        # Add positional encoding
        src = self.pos_encoder(src)
        
        # Pass through transformer encoder
        output = self.transformer_encoder(
            src,
            src_mask,
            src_key_padding_mask
        )
        
        # Use the last sequence position for classification
        output = output[:, -1, :]
        
        # Decode to get predictions
        output = self.decoder(output)
        
        return output
    
    def create_mask(self, seq_len: int) -> torch.Tensor:
        """
        Create causal mask for transformer.
        
        Args:
            seq_len: Length of sequence
            
        Returns:
            Causal mask tensor
        """
        mask = (torch.triu(torch.ones(seq_len, seq_len)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask
"""
Custom loss functions including Dynamic Time Warping (DTW) loss.
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Optional

def dtw_loss(pred_sequence: torch.Tensor,
            target_sequence: torch.Tensor,
            mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Compute Dynamic Time Warping loss between predicted and target sequences.
    
    Args:
        pred_sequence: Predicted sequence of shape (batch_size, seq_len, num_features)
        target_sequence: Target sequence of shape (batch_size, seq_len, num_features)
        mask: Optional mask for variable length sequences
        
    Returns:
        DTW loss value
    """
    batch_size, seq_len, num_features = pred_sequence.shape
    device = pred_sequence.device
    
    # Initialize DTW matrix
    dtw_matrix = torch.ones(batch_size, seq_len + 1, seq_len + 1,
                          device=device) * float('inf')
    dtw_matrix[:, 0, 0] = 0
    
    # Compute pairwise distances
    for i in range(1, seq_len + 1):
        for j in range(1, seq_len + 1):
            cost = torch.sum(
                (pred_sequence[:, i-1] - target_sequence[:, j-1])**2,
                dim=1
            )
            
            # Update DTW matrix
            dtw_matrix[:, i, j] = cost + torch.min(
                torch.stack([
                    dtw_matrix[:, i-1, j],      # insertion
                    dtw_matrix[:, i, j-1],      # deletion
                    dtw_matrix[:, i-1, j-1]     # match
                ]), dim=0)[0]
    
    # Apply mask if provided
    if mask is not None:
        valid_lengths = mask.sum(dim=1)
        batch_indices = torch.arange(batch_size, device=device)
        dtw_loss = dtw_matrix[batch_indices, valid_lengths, valid_lengths]
    else:
        dtw_loss = dtw_matrix[:, -1, -1]
    
    return dtw_loss.mean()

class CombinedProgressionLoss(nn.Module):
    """
    Combined loss function for disease progression prediction.
    Combines cross-entropy for stage classification and DTW for temporal alignment.
    """
    def __init__(self, dtw_weight: float = 0.3):
        super().__init__()
        self.dtw_weight = dtw_weight
        self.ce_loss = nn.CrossEntropyLoss()
        
    def forward(self,
               pred_stages: torch.Tensor,
               target_stages: torch.Tensor,
               pred_sequence: torch.Tensor,
               target_sequence: torch.Tensor,
               mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            pred_stages: Predicted disease stages
            target_stages: Target disease stages
            pred_sequence: Predicted temporal sequence
            target_sequence: Target temporal sequence
            mask: Optional mask for variable length sequences
            
        Returns:
            Combined loss value
        """
        # Compute classification loss
        ce_loss = self.ce_loss(pred_stages, target_stages)
        
        # Compute DTW loss
        temporal_loss = dtw_loss(pred_sequence, target_sequence, mask)
        
        # Combine losses
        total_loss = (1 - self.dtw_weight) * ce_loss + self.dtw_weight * temporal_loss
        
        return total_loss
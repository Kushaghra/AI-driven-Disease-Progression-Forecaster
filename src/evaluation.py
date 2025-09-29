"""
Utility functions for evaluation and visualization.
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from typing import List, Dict, Tuple
import torch
import pandas as pd

def plot_disease_progression(time_points: List[float],
                           predictions: List[int],
                           true_stages: List[int],
                           patient_id: str,
                           save_path: str = None):
    """
    Plot predicted vs actual disease progression for a patient.
    
    Args:
        time_points: List of time points
        predictions: List of predicted disease stages
        true_stages: List of true disease stages
        patient_id: Patient identifier
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(time_points, predictions, 'b-', label='Predicted Stage', marker='o')
    plt.plot(time_points, true_stages, 'r--', label='True Stage', marker='x')
    plt.xlabel('Time')
    plt.ylabel('Disease Stage')
    plt.title(f'Disease Progression - Patient {patient_id}')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def compute_stage_metrics(y_true: np.ndarray,
                         y_pred: np.ndarray,
                         stage_names: List[str]) -> Dict:
    """
    Compute classification metrics for disease stages.
    
    Args:
        y_true: True stage labels
        y_pred: Predicted stage labels
        stage_names: Names of disease stages
        
    Returns:
        Dictionary containing evaluation metrics
    """
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Get classification report
    report = classification_report(y_true, y_pred,
                                 target_names=stage_names,
                                 output_dict=True)
    
    # Compute stage-wise accuracy
    stage_accuracy = {}
    for i, stage in enumerate(stage_names):
        stage_mask = (y_true == i)
        if np.sum(stage_mask) > 0:
            stage_accuracy[stage] = np.mean(y_pred[stage_mask] == i)
    
    return {
        "confusion_matrix": cm,
        "classification_report": report,
        "stage_accuracy": stage_accuracy
    }

def plot_confusion_matrix(cm: np.ndarray,
                         stage_names: List[str],
                         save_path: str = None):
    """
    Plot confusion matrix for disease stage prediction.
    
    Args:
        cm: Confusion matrix
        stage_names: Names of disease stages
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=stage_names,
                yticklabels=stage_names)
    plt.xlabel('Predicted Stage')
    plt.ylabel('True Stage')
    plt.title('Confusion Matrix - Disease Stage Prediction')
    
    if save_path:
        plt.savefig(save_path)
    plt.close()

def analyze_temporal_patterns(sequences: torch.Tensor,
                            stages: torch.Tensor,
                            feature_names: List[str]) -> pd.DataFrame:
    """
    Analyze temporal patterns in feature sequences across disease stages.
    
    Args:
        sequences: Temporal sequences of features
        stages: Disease stage labels
        feature_names: Names of features
        
    Returns:
        DataFrame containing temporal pattern analysis
    """
    results = []
    
    for stage in torch.unique(stages):
        stage_sequences = sequences[stages == stage]
        
        # Compute statistics for each feature
        for i, feature in enumerate(feature_names):
            feature_data = stage_sequences[:, :, i]
            
            results.append({
                'stage': stage.item(),
                'feature': feature,
                'mean': feature_data.mean().item(),
                'std': feature_data.std().item(),
                'max': feature_data.max().item(),
                'min': feature_data.min().item()
            })
    
    return pd.DataFrame(results)
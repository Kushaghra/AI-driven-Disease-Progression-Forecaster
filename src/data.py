"""
Data loading and preprocessing utilities for handling temporal medical data.
"""
import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Optional
from sklearn.preprocessing import StandardScaler

class TemporalDataLoader:
    def __init__(self, missing_value_strategy: str = "forward_fill"):
        """
        Initialize the temporal data loader.
        
        Args:
            missing_value_strategy: Strategy for handling missing values
                                  ('forward_fill', 'backward_fill', or 'interpolate')
        """
        self.missing_value_strategy = missing_value_strategy
        self.scalers = {}
        
    def load_and_preprocess(self, 
                           data_path: str,
                           time_col: str,
                           feature_cols: List[str],
                           patient_id_col: str) -> Tuple[pd.DataFrame, Dict]:
        """
        Load and preprocess temporal patient data.
        
        Args:
            data_path: Path to the data file
            time_col: Name of the column containing temporal information
            feature_cols: List of feature column names
            patient_id_col: Name of the patient ID column
            
        Returns:
            Preprocessed DataFrame and preprocessing metadata
        """
        # Load data
        df = pd.read_csv(data_path)
        
        # Sort by patient ID and time
        df = df.sort_values([patient_id_col, time_col])
        
        # Handle missing values
        if self.missing_value_strategy == "forward_fill":
            df[feature_cols] = df.groupby(patient_id_col)[feature_cols].ffill()
        elif self.missing_value_strategy == "backward_fill":
            df[feature_cols] = df.groupby(patient_id_col)[feature_cols].bfill()
        elif self.missing_value_strategy == "interpolate":
            df[feature_cols] = df.groupby(patient_id_col)[feature_cols].apply(
                lambda x: x.interpolate(method='linear')
            )
            
        # Scale features
        for col in feature_cols:
            scaler = StandardScaler()
            df[col] = scaler.fit_transform(df[col].values.reshape(-1, 1))
            self.scalers[col] = scaler
            
        return df, {"scalers": self.scalers}
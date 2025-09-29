"""
Data preprocessing utilities for handling temporal medical data.
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
from sklearn.preprocessing import StandardScaler, LabelEncoder
import torch
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence

class TemporalPreprocessor:
    def __init__(self,
                feature_columns: List[str],
                target_column: str = 'disease_stage',
                time_column: str = 'timestamp',
                patient_id_column: str = 'patient_id',
                missing_strategy: str = 'forward_fill'):
        """
        Initialize the temporal data preprocessor.
        
        Args:
            feature_columns: List of feature column names
            target_column: Name of the target column (e.g., disease stage)
            time_column: Name of the timestamp column
            patient_id_column: Name of the patient ID column
            missing_strategy: Strategy for handling missing values
        """
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.time_column = time_column
        self.patient_id_column = patient_id_column
        self.missing_strategy = missing_strategy
        
        # Initialize preprocessing objects
        self.scalers = {col: StandardScaler() for col in feature_columns}
        self.target_encoder = LabelEncoder()
        self.fitted = False
    
    def fit(self, df: pd.DataFrame) -> None:
        """
        Fit preprocessing parameters to the data.
        
        Args:
            df: Input DataFrame containing temporal patient data
        """
        # Fit feature scalers
        for col in self.feature_columns:
            self.scalers[col].fit(df[col].values.reshape(-1, 1))
            
        # Fit target encoder
        self.target_encoder.fit(df[self.target_column])
        
        self.fitted = True
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply preprocessing transformations to the data.
        
        Args:
            df: Input DataFrame containing temporal patient data
            
        Returns:
            Preprocessed DataFrame
        """
        if not self.fitted:
            raise ValueError("Preprocessor must be fitted before transform")
            
        df = df.copy()
        
        # Handle missing values
        if self.missing_strategy == 'forward_fill':
            df[self.feature_columns] = df.groupby(self.patient_id_column)[
                self.feature_columns].ffill()
        elif self.missing_strategy == 'backward_fill':
            df[self.feature_columns] = df.groupby(self.patient_id_column)[
                self.feature_columns].bfill()
        elif self.missing_strategy == 'interpolate':
            df[self.feature_columns] = df.groupby(self.patient_id_column)[
                self.feature_columns].apply(lambda x: x.interpolate())
            
        # Scale features
        for col in self.feature_columns:
            df[col] = self.scalers[col].transform(df[col].values.reshape(-1, 1))
            
        # Encode target
        df[self.target_column] = self.target_encoder.transform(df[self.target_column])
        
        return df
    
    def convert_to_sequences(self,
                           df: pd.DataFrame,
                           max_len: Optional[int] = None
                           ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert preprocessed data into padded sequences for model input.
        
        Args:
            df: Preprocessed DataFrame
            max_len: Maximum sequence length (if None, use longest sequence)
            
        Returns:
            Tuple of (padded_sequences, sequence_lengths, targets)
        """
        sequences = []
        lengths = []
        targets = []
        
        for patient_id in df[self.patient_id_column].unique():
            patient_data = df[df[self.patient_id_column] == patient_id]
            
            # Extract features and target
            seq = torch.tensor(patient_data[self.feature_columns].values, 
                             dtype=torch.float32)
            target = torch.tensor(patient_data[self.target_column].iloc[-1],
                                dtype=torch.long)
            
            sequences.append(seq)
            lengths.append(len(seq))
            targets.append(target)
        
        # Convert to tensors and pad sequences
        lengths = torch.tensor(lengths)
        targets = torch.stack(targets)
        
        if max_len is not None:
            sequences = [s[:max_len] for s in sequences]
            lengths = torch.clamp(lengths, max=max_len)
            
        padded_sequences = pad_sequence(sequences, batch_first=True)
        
        return padded_sequences, lengths, targets
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional temporal features from visit timestamps.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with additional temporal features
        """
        df = df.copy()
        
        # Sort by patient and time
        df = df.sort_values([self.patient_id_column, self.time_column])
        
        # Calculate time since first visit
        df['time_since_first'] = df.groupby(self.patient_id_column)[
            self.time_column].transform(lambda x: x - x.iloc[0])
        
        # Calculate time since last visit
        df['time_since_last'] = df.groupby(self.patient_id_column)[
            self.time_column].diff()
        
        # Calculate visit number
        df['visit_number'] = df.groupby(self.patient_id_column).cumcount()
        
        # Calculate moving averages of features
        for col in self.feature_columns:
            df[f'{col}_ma3'] = df.groupby(self.patient_id_column)[col].transform(
                lambda x: x.rolling(window=3, min_periods=1).mean()
            )
            df[f'{col}_ma5'] = df.groupby(self.patient_id_column)[col].transform(
                lambda x: x.rolling(window=5, min_periods=1).mean()
            )
        
        return df
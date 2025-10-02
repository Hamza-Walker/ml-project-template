"""Data preprocessing utilities."""

import pandas as pd
import numpy as np
from typing import Union, List, Dict, Any, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import logging

logger = logging.getLogger(__name__)


def preprocess_data(
    data: pd.DataFrame, 
    target_column: Optional[str] = None,
    numeric_strategy: str = "mean",
    categorical_strategy: str = "most_frequent",
    scale_features: bool = True,
    scaler_type: str = "standard"
) -> Dict[str, Any]:
    """
    Comprehensive data preprocessing pipeline.
    
    Args:
        data: Input DataFrame
        target_column: Name of target column (if any)
        numeric_strategy: Strategy for imputing numeric values
        categorical_strategy: Strategy for imputing categorical values
        scale_features: Whether to scale numeric features
        scaler_type: Type of scaler ('standard' or 'minmax')
        
    Returns:
        Dictionary with processed data and fitted preprocessors
    """
    logger.info("Starting data preprocessing...")
    
    # Make a copy to avoid modifying original data
    df = data.copy()
    
    # Separate features and target
    if target_column and target_column in df.columns:
        X = df.drop(columns=[target_column])
        y = df[target_column]
    else:
        X = df
        y = None
    
    # Identify column types
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    logger.info(f"Numeric columns: {numeric_cols}")
    logger.info(f"Categorical columns: {categorical_cols}")
    
    preprocessors = {}
    
    # Handle numeric columns
    if numeric_cols:
        # Impute missing values
        numeric_imputer = SimpleImputer(strategy=numeric_strategy)
        X[numeric_cols] = numeric_imputer.fit_transform(X[numeric_cols])
        preprocessors['numeric_imputer'] = numeric_imputer
        
        # Scale features
        if scale_features:
            if scaler_type == "standard":
                scaler = StandardScaler()
            elif scaler_type == "minmax":
                scaler = MinMaxScaler()
            else:
                raise ValueError(f"Unknown scaler type: {scaler_type}")
            
            X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
            preprocessors['scaler'] = scaler
    
    # Handle categorical columns
    if categorical_cols:
        # Impute missing values
        categorical_imputer = SimpleImputer(strategy=categorical_strategy)
        X[categorical_cols] = categorical_imputer.fit_transform(X[categorical_cols])
        preprocessors['categorical_imputer'] = categorical_imputer
        
        # Encode categorical variables
        label_encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
        
        preprocessors['label_encoders'] = label_encoders
    
    # Handle target variable if provided
    if y is not None and y.dtype == 'object':
        target_encoder = LabelEncoder()
        y_encoded = target_encoder.fit_transform(y.astype(str))
        preprocessors['target_encoder'] = target_encoder
    else:
        y_encoded = y
    
    logger.info("Data preprocessing completed")
    
    return {
        'X': X,
        'y': y_encoded,
        'preprocessors': preprocessors,
        'numeric_columns': numeric_cols,
        'categorical_columns': categorical_cols
    }


def clean_data(data: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """
    Basic data cleaning operations.
    
    Args:
        data: Input DataFrame
        drop_duplicates: Whether to drop duplicate rows
        
    Returns:
        Cleaned DataFrame
    """
    logger.info("Starting data cleaning...")
    
    df = data.copy()
    initial_shape = df.shape
    
    # Remove completely empty rows
    df = df.dropna(how='all')
    
    # Remove completely empty columns
    df = df.dropna(axis=1, how='all')
    
    # Drop duplicates if requested
    if drop_duplicates:
        df = df.drop_duplicates()
    
    # Reset index
    df = df.reset_index(drop=True)
    
    final_shape = df.shape
    logger.info(f"Data shape: {initial_shape} -> {final_shape}")
    
    return df


def get_data_profile(data: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate a comprehensive data profile.
    
    Args:
        data: Input DataFrame
        
    Returns:
        Dictionary with data profiling information
    """
    profile = {
        'shape': data.shape,
        'columns': data.columns.tolist(),
        'dtypes': data.dtypes.to_dict(),
        'missing_values': data.isnull().sum().to_dict(),
        'missing_percentage': (data.isnull().sum() / len(data) * 100).to_dict(),
        'duplicate_rows': data.duplicated().sum(),
        'memory_usage': data.memory_usage(deep=True).sum()
    }
    
    # Numeric column statistics
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    if not numeric_cols.empty:
        profile['numeric_stats'] = data[numeric_cols].describe().to_dict()
    
    # Categorical column statistics
    categorical_cols = data.select_dtypes(include=['object', 'category']).columns
    if not categorical_cols.empty:
        profile['categorical_stats'] = {}
        for col in categorical_cols:
            profile['categorical_stats'][col] = {
                'unique_count': data[col].nunique(),
                'top_values': data[col].value_counts().head().to_dict()
            }
    
    return profile

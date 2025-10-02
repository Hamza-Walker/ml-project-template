"""Data loading utilities."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


def load_data(file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """
    Load data from various file formats.
    
    Args:
        file_path: Path to the data file
        **kwargs: Additional arguments passed to pandas read functions
        
    Returns:
        DataFrame containing the loaded data
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    suffix = file_path.suffix.lower()
    
    try:
        if suffix == '.csv':
            return pd.read_csv(file_path, **kwargs)
        elif suffix == '.parquet':
            return pd.read_parquet(file_path, **kwargs)
        elif suffix == '.json':
            return pd.read_json(file_path, **kwargs)
        elif suffix in ['.xlsx', '.xls']:
            return pd.read_excel(file_path, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
            
    except Exception as e:
        logger.error(f"Error loading data from {file_path}: {e}")
        raise


def save_data(
    data: pd.DataFrame, 
    file_path: Union[str, Path], 
    format: Optional[str] = None,
    **kwargs
) -> None:
    """
    Save data to various file formats.
    
    Args:
        data: DataFrame to save
        file_path: Path where to save the data
        format: File format (inferred from extension if None)
        **kwargs: Additional arguments passed to pandas save functions
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    if format is None:
        format = file_path.suffix.lower()
    
    try:
        if format == '.csv':
            data.to_csv(file_path, index=False, **kwargs)
        elif format == '.parquet':
            data.to_parquet(file_path, index=False, **kwargs)
        elif format == '.json':
            data.to_json(file_path, **kwargs)
        elif format in ['.xlsx', '.xls']:
            data.to_excel(file_path, index=False, **kwargs)
        else:
            raise ValueError(f"Unsupported file format: {format}")
            
        logger.info(f"Data saved successfully to {file_path}")
        
    except Exception as e:
        logger.error(f"Error saving data to {file_path}: {e}")
        raise


def load_sample_data(dataset: str = "iris") -> pd.DataFrame:
    """
    Load sample datasets for testing and experimentation.
    
    Args:
        dataset: Name of the sample dataset
        
    Returns:
        Sample dataset as DataFrame
    """
    from sklearn.datasets import load_iris, load_diabetes, fetch_california_housing
    
    datasets = {
        "iris": load_iris,
        "diabetes": load_diabetes,
        "california_housing": fetch_california_housing,
    }
    
    if dataset not in datasets:
        raise ValueError(f"Unknown dataset: {dataset}. Available: {list(datasets.keys())}")
    
    data = datasets[dataset]()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    return df

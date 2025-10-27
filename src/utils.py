"""
Utility functions for Idilio TV case study.
Provides common I/O, validation, and helper functions.
"""

from pathlib import Path
from typing import List, Tuple, Optional, Union, Dict, Any
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yaml
from loguru import logger


def read_csv_df(file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
    """
    Read CSV file into pandas DataFrame with error handling.
    
    Args:
        file_path: Path to CSV file
        **kwargs: Additional arguments for pd.read_csv
        
    Returns:
        pandas DataFrame
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file cannot be read as CSV
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")
    
    try:
        df = pd.read_csv(file_path, **kwargs)
        logger.info(f"Successfully loaded CSV: {file_path} ({len(df)} rows, {len(df.columns)} columns)")
        return df
    except Exception as e:
        logger.error(f"Failed to read CSV {file_path}: {e}")
        raise ValueError(f"Failed to read CSV {file_path}: {e}")


# DEPRECATED: Parquet I/O functions removed in favor of database-first approach
# All data should now be read from and written to PostgreSQL tables/views
# 
# def read_parquet_df(file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
#     """DEPRECATED: Use database queries instead (see src.db.run_sql.fetch_df)"""
#     raise NotImplementedError("Parquet I/O deprecated. Use database queries: from src.db.run_sql import fetch_df")
# 
# def to_parquet_df(df: pd.DataFrame, file_path: Union[str, Path], **kwargs) -> None:
#     """DEPRECATED: Use database tables instead (see src.db.run_sql.create_table_as)"""
#     raise NotImplementedError("Parquet I/O deprecated. Write to database: from src.db.run_sql import create_table_as")


def ensure_dir(directory_path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if necessary.
    
    Args:
        directory_path: Path to directory
        
    Returns:
        Path object of the directory
    """
    directory_path = Path(directory_path)
    directory_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Directory ensured: {directory_path}")
    return directory_path


def save_figure(fig: plt.Figure, file_path: Union[str, Path], 
                dpi: int = 300, bbox_inches: str = 'tight') -> None:
    """
    Save matplotlib figure with directory creation and proper cleanup.
    
    Args:
        fig: Matplotlib figure object
        file_path: Output file path
        dpi: Resolution for saved figure
        bbox_inches: Bounding box setting
        
    Raises:
        ValueError: If figure cannot be saved
    """
    file_path = Path(file_path)
    
    # Ensure directory exists
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        fig.savefig(file_path, dpi=dpi, bbox_inches=bbox_inches)
        plt.close(fig)  # Close figure to free memory
        logger.info(f"Successfully saved figure: {file_path}")
    except Exception as e:
        logger.error(f"Failed to save figure {file_path}: {e}")
        raise ValueError(f"Failed to save figure {file_path}: {e}")


def compute_window_bounds(cutoff_date: pd.Timestamp, days: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """
    Compute start and end dates for a time window.
    
    Args:
        cutoff_date: End date of the window
        days: Number of days in the window
        
    Returns:
        Tuple of (start_date, end_date)
    """
    start_date = cutoff_date - pd.Timedelta(days=days)
    end_date = cutoff_date
    
    logger.debug(f"Window bounds: {start_date} to {end_date} ({days} days)")
    return start_date, end_date


def validate_required_columns(df: pd.DataFrame, required_columns: List[str]) -> None:
    """
    Validate that DataFrame contains all required columns.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        
    Raises:
        ValueError: If any required columns are missing
    """
    missing_columns = set(required_columns) - set(df.columns)
    
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    logger.info(f"All required columns present: {required_columns}")


def safe_ratio(numerator: Union[int, float, pd.Series], 
               denominator: Union[int, float, pd.Series]) -> Union[float, pd.Series]:
    """
    Compute ratio with zero-division protection.
    
    Args:
        numerator: Numerator value(s)
        denominator: Denominator value(s)
        
    Returns:
        Ratio value(s), 0.0 where denominator is zero
    """
    if isinstance(numerator, pd.Series) or isinstance(denominator, pd.Series):
        # Handle pandas Series
        result = numerator / denominator
        result = result.fillna(0.0)  # Replace NaN with 0.0
        result = result.replace([np.inf, -np.inf], 0.0)  # Replace inf with 0.0
        return result
    else:
        # Handle scalar values
        if denominator == 0:
            return 0.0
        return numerator / denominator


def load_config(config_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file. If None, uses default src/config.yaml
        
    Returns:
        Dictionary with configuration parameters
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        ValueError: If config file is invalid YAML
    """
    if config_path is None:
        # Default to src/config.yaml
        config_path = Path(__file__).parent / "config.yaml"
    else:
        config_path = Path(config_path)
    
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Successfully loaded config from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load config from {config_path}: {e}")
        raise ValueError(f"Failed to load config from {config_path}: {e}")

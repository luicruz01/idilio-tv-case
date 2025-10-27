"""
src/modeling/prepare_supervised_dataset.py

Purpose: Validate and prepare the supervised learning dataset.
Ensures processed.churn_purchase_dataset is complete and ready for modeling.

Usage:
    python -m src.modeling.prepare_supervised_dataset
    OR
    python src/modeling/prepare_supervised_dataset.py
"""
import sys
from pathlib import Path

# Add project root to path for direct script execution
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import yaml
from loguru import logger

from src.db.run_sql import fetch_df
from src.db.engine import get_engine


def load_config() -> dict:
    """Load configuration from config.yaml."""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def validate_dataset(df: pd.DataFrame, config: dict) -> dict:
    """
    Validate the supervised dataset for modeling readiness.
    
    Args:
        df: Input DataFrame from processed.churn_purchase_dataset
        config: Configuration dictionary
    
    Returns:
        Dictionary with validation results
    """
    results = {
        "valid": True,
        "warnings": [],
        "errors": [],
        "stats": {}
    }
    
    # Extract config parameters
    id_column = config["preprocessing"]["id_column"]
    targets = config["preprocessing"]["supervised"]["targets"]
    
    # Basic shape checks
    results["stats"]["n_rows"] = len(df)
    results["stats"]["n_columns"] = len(df.columns)
    logger.info(f"Dataset shape: {df.shape}")
    
    # Check ID column exists
    if id_column not in df.columns:
        results["errors"].append(f"Missing ID column: {id_column}")
        results["valid"] = False
    else:
        results["stats"]["n_unique_ids"] = df[id_column].nunique()
        if df[id_column].nunique() != len(df):
            results["warnings"].append(f"Duplicate IDs found in {id_column}")
    
    # Check targets exist and are binary
    for target_name, target_col in targets.items():
        if target_col not in df.columns:
            results["errors"].append(f"Missing target column: {target_col} (for {target_name})")
            results["valid"] = False
        else:
            unique_vals = df[target_col].dropna().unique()
            results["stats"][f"{target_name}_unique_values"] = sorted(unique_vals.tolist())
            results["stats"][f"{target_name}_null_count"] = df[target_col].isna().sum()
            results["stats"][f"{target_name}_positive_rate"] = df[target_col].mean()
            
            # Check if binary
            if not set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                results["errors"].append(
                    f"Target {target_col} is not binary (0/1): found values {unique_vals}"
                )
                results["valid"] = False
            
            # Warn on class imbalance
            positive_rate = df[target_col].mean()
            if positive_rate < 0.05 or positive_rate > 0.95:
                results["warnings"].append(
                    f"Severe class imbalance in {target_name}: {positive_rate:.1%} positive"
                )
    
    # Check for missing values in features
    feature_cols = [col for col in df.columns 
                   if col != id_column and col not in targets.values()]
    
    missing_counts = df[feature_cols].isna().sum()
    cols_with_missing = missing_counts[missing_counts > 0]
    
    if len(cols_with_missing) > 0:
        results["warnings"].append(
            f"Features with missing values: {len(cols_with_missing)} columns"
        )
        results["stats"]["features_with_missing"] = cols_with_missing.to_dict()
    
    # Check for constant features (zero variance)
    numeric_features = df[feature_cols].select_dtypes(include=[np.number]).columns
    constant_features = []
    for col in numeric_features:
        if df[col].nunique() <= 1:
            constant_features.append(col)
    
    if constant_features:
        results["warnings"].append(
            f"Constant features found: {len(constant_features)} columns"
        )
        results["stats"]["constant_features"] = constant_features
    
    # Check data types
    categorical_features = df[feature_cols].select_dtypes(include=['object', 'category']).columns.tolist()
    if categorical_features:
        results["stats"]["categorical_features"] = categorical_features
        logger.info(f"Found {len(categorical_features)} categorical features")
    
    results["stats"]["numeric_features_count"] = len(numeric_features)
    
    return results


def main():
    """Main execution function."""
    logger.info("=" * 80)
    logger.info("Supervised Dataset Validation")
    logger.info("=" * 80)
    
    # Load configuration
    logger.info("Loading configuration...")
    config = load_config()
    
    # Get database engine
    engine = get_engine()
    
    # Load dataset from database
    logger.info("Loading dataset from processed.churn_purchase_dataset...")
    try:
        df = fetch_df("SELECT * FROM processed.churn_purchase_dataset;", engine=engine)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.error("Please ensure Phase 6 has been completed and the dataset exists.")
        return
    
    # Validate dataset
    logger.info("Validating dataset...")
    validation_results = validate_dataset(df, config)
    
    # Report results
    logger.info("=" * 80)
    logger.info("VALIDATION RESULTS")
    logger.info("=" * 80)
    
    # Stats
    logger.info("\nDataset Statistics:")
    for key, value in validation_results["stats"].items():
        if isinstance(value, (dict, list)) and len(str(value)) > 100:
            logger.info(f"  {key}: {len(value)} items")
        else:
            logger.info(f"  {key}: {value}")
    
    # Warnings
    if validation_results["warnings"]:
        logger.warning("\nWarnings:")
        for warning in validation_results["warnings"]:
            logger.warning(f"  - {warning}")
    
    # Errors
    if validation_results["errors"]:
        logger.error("\nErrors:")
        for error in validation_results["errors"]:
            logger.error(f"  - {error}")
    
    # Final status
    logger.info("=" * 80)
    if validation_results["valid"]:
        logger.success("✓ Dataset is valid and ready for modeling")
        logger.info("You can now run: python -m src.modeling.train_predictive_models")
    else:
        logger.error("✗ Dataset validation failed")
        logger.error("Please fix the errors above before proceeding to modeling")
    
    logger.info("=" * 80)


if __name__ == "__main__":
    main()


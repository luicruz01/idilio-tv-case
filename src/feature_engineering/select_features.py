"""
src/feature_engineering/select_features.py
Build processed datasets for clustering and supervised learning.

This module:
  1. Expands wildcard feature patterns from config.yaml
  2. Builds processed.clustering_dataset (numeric features only, scaled)
  3. Builds processed.churn_purchase_dataset (features + targets, OHE handling)
  4. Handles scaling and encoding per preprocessing config
"""
from pathlib import Path
from typing import Dict, List, Any
import re

import pandas as pd
import yaml
from loguru import logger
from sqlalchemy import text
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler, RobustScaler

import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.db.sql_loader import render_sql
from src.db.run_sql import execute_sql, fetch_df
from src.db.engine import get_engine


def load_config() -> Dict[str, Any]:
    """Load configuration from src/config.yaml."""
    config_path = Path(__file__).parent.parent / "config.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Configuration loaded from {config_path}")
    return config


def get_available_columns(schema: str, table: str) -> List[str]:
    """
    Query available columns from a table using information_schema.
    
    Args:
        schema: Schema name (e.g., 'features')
        table: Table name (e.g., 'user_features')
    
    Returns:
        List of column names
    """
    engine = get_engine()
    query = f"""
        SELECT column_name
        FROM information_schema.columns
        WHERE table_schema = '{schema}'
          AND table_name = '{table}'
        ORDER BY ordinal_position
    """
    
    df = fetch_df(query, engine)
    columns = df['column_name'].tolist()
    
    logger.info(f"Found {len(columns)} columns in {schema}.{table}")
    return columns


def expand_wildcards(patterns: List[str], available_columns: List[str]) -> List[str]:
    """
    Expand wildcard patterns (e.g., '*_30d') into concrete column names.
    
    Args:
        patterns: List of feature patterns (may include wildcards like '*_30d')
        available_columns: List of all available column names
    
    Returns:
        List of expanded column names (deduplicated and sorted)
    
    Example:
        patterns = ['*_30d', 'country', 'device']
        available_columns = ['plays_30d', 'sessions_30d', 'country', 'device', 'user_id']
        Returns: ['plays_30d', 'sessions_30d', 'country', 'device']
    """
    expanded = []
    
    for pattern in patterns:
        if '*' in pattern:
            # Convert wildcard pattern to regex
            regex_pattern = pattern.replace('*', '.*')
            regex = re.compile(f'^{regex_pattern}$')
            
            # Find matching columns
            matches = [col for col in available_columns if regex.match(col)]
            expanded.extend(matches)
            
            logger.debug(f"Pattern '{pattern}' matched {len(matches)} columns")
        else:
            # Literal column name
            if pattern in available_columns:
                expanded.append(pattern)
            else:
                logger.warning(f"Column '{pattern}' not found in available columns")
    
    # Deduplicate and sort
    expanded = sorted(set(expanded))
    logger.info(f"Expanded {len(patterns)} patterns to {len(expanded)} columns")
    
    return expanded


def identify_numeric_features(
    features: List[str],
    categoricals: List[str],
    id_column: str
) -> List[str]:
    """
    Filter feature list to include only numeric columns (exclude categoricals and id).
    
    Args:
        features: List of all feature column names
        categoricals: List of categorical column names
        id_column: Identifier column to exclude
    
    Returns:
        List of numeric feature column names
    """
    numeric = [
        f for f in features 
        if f not in categoricals and f != id_column
    ]
    
    logger.info(f"Identified {len(numeric)} numeric features (excluded {len(categoricals)} categoricals and id)")
    return numeric


def get_distinct_values(schema: str, table: str, column: str, limit: int = 100) -> List[str]:
    """
    Query distinct values for a categorical column.
    
    Args:
        schema: Schema name
        table: Table name
        column: Column name
        limit: Maximum number of distinct values to return (for safety)
    
    Returns:
        List of distinct values (sorted)
    """
    engine = get_engine()
    query = f"""
        SELECT DISTINCT {column}
        FROM {schema}.{table}
        WHERE {column} IS NOT NULL
        ORDER BY {column}
        LIMIT {limit}
    """
    
    df = fetch_df(query, engine)
    values = df[column].tolist()
    
    if len(values) >= limit:
        logger.warning(
            f"Column '{column}' has {len(values)}+ distinct values (capped at {limit}). "
            "Consider reducing cardinality or using target encoding."
        )
    
    logger.debug(f"Column '{column}' has {len(values)} distinct values")
    return values


def build_clustering_dataset(config: Dict[str, Any], available_columns: List[str]) -> None:
    """
    Build processed.clustering_dataset from features.user_features.
    
    Args:
        config: Full configuration dictionary
        available_columns: List of available columns in features.user_features
    """
    logger.info("=" * 80)
    logger.info("Building processed.clustering_dataset")
    logger.info("=" * 80)
    
    # Extract config parameters
    preprocessing = config["preprocessing"]
    clustering_config = preprocessing["clustering"]
    id_column = preprocessing["id_column"]
    
    # Get feature list from datasets.clustering_features
    clustering_features_raw = config["datasets"]["clustering_features"]
    
    # Expand wildcards
    clustering_features = expand_wildcards(clustering_features_raw, available_columns)
    
    # Filter to numeric features only (exclude categoricals)
    categoricals = preprocessing["dtypes"]["categoricals"]
    numeric_features = identify_numeric_features(clustering_features, categoricals, id_column)
    
    if not numeric_features:
        logger.error("No numeric features found for clustering dataset")
        raise ValueError("Cannot build clustering dataset without numeric features")
    
    logger.info(f"Selected {len(numeric_features)} numeric features for clustering")
    
    # Prepare template parameters
    schemas = {
        "features": "features",
        "processed": "processed"
    }
    
    params = {
        "id_column": id_column,
        "numeric_features": numeric_features,
        "scaler": clustering_config["scaler"],
        "normalize_l2": clustering_config.get("normalize_l2", False)
    }
    
    logger.info(f"Clustering config: scaler={params['scaler']}, normalize_l2={params['normalize_l2']}")
    
    # Render and execute SQL template
    sql = render_sql(
        "processed/clustering_dataset.sql.j2",
        schemas=schemas,
        params=params
    )
    
    execute_sql(sql)
    
    # Verify row count
    engine = get_engine()
    count_query = "SELECT COUNT(*) as count FROM processed.clustering_dataset"
    count_df = fetch_df(count_query, engine)
    row_count = count_df.iloc[0]["count"]
    
    logger.success(f"✓ processed.clustering_dataset created with {row_count} rows")


def build_churn_purchase_dataset_sql_ohe(
    config: Dict[str, Any],
    available_columns: List[str],
    supervised_features: List[str]
) -> None:
    """
    Build processed.churn_purchase_dataset with SQL-based one-hot encoding.
    
    Args:
        config: Full configuration dictionary
        available_columns: List of available columns in features.user_features
        supervised_features: Expanded list of supervised features
    """
    logger.info("Building processed.churn_purchase_dataset with SQL OHE")
    
    preprocessing = config["preprocessing"]
    supervised_config = preprocessing["supervised"]
    id_column = preprocessing["id_column"]
    categoricals = preprocessing["dtypes"]["categoricals"]
    
    # Filter categoricals to those present in supervised_features
    present_categoricals = [c for c in categoricals if c in supervised_features]
    
    # Get distinct values for each categorical (for OHE mapping)
    ohe_map = {}
    for categorical in present_categoricals:
        values = get_distinct_values("features", "user_features", categorical, limit=50)
        ohe_map[categorical] = values
    
    logger.info(f"OHE mapping: {', '.join([f'{k}({len(v)})' for k, v in ohe_map.items()])}")
    
    # Prepare targets
    targets_config = config["targets"]
    targets = {
        "churn": targets_config.get("churn", "churned_30d"),
        "purchase": targets_config.get("purchase", "will_purchase")
    }
    
    # Verify targets exist in available columns
    missing_targets = {k: v for k, v in targets.items() if v not in available_columns}
    if missing_targets:
        logger.warning(f"Targets not found in features.user_features: {missing_targets}")
        # Remove missing targets (will be NULL in SQL)
        targets = {k: v for k, v in targets.items() if v in available_columns}
    
    # Prepare template parameters
    schemas = {
        "features": "features",
        "processed": "processed"
    }
    
    params = {
        "id_column": id_column,
        "features": supervised_features,
        "targets": targets,
        "categoricals": present_categoricals,
        "ohe_in_sql": True,
        "ohe_drop": supervised_config.get("ohe_drop", "first"),
        "ohe_map": ohe_map
    }
    
    # Render and execute SQL template
    sql = render_sql(
        "processed/churn_purchase_dataset.sql.j2",
        schemas=schemas,
        params=params
    )
    
    execute_sql(sql)
    
    # Verify row count
    engine = get_engine()
    count_query = "SELECT COUNT(*) as count FROM processed.churn_purchase_dataset"
    count_df = fetch_df(count_query, engine)
    row_count = count_df.iloc[0]["count"]
    
    logger.success(f"✓ processed.churn_purchase_dataset created with {row_count} rows (SQL OHE)")


def build_churn_purchase_dataset_python_ohe(
    config: Dict[str, Any],
    available_columns: List[str],
    supervised_features: List[str]
) -> None:
    """
    Build processed.churn_purchase_dataset with Python-based one-hot encoding and scaling.
    
    Args:
        config: Full configuration dictionary
        available_columns: List of available columns in features.user_features
        supervised_features: Expanded list of supervised features
    """
    logger.info("Building processed.churn_purchase_dataset with Python OHE")
    
    preprocessing = config["preprocessing"]
    supervised_config = preprocessing["supervised"]
    id_column = preprocessing["id_column"]
    categoricals = preprocessing["dtypes"]["categoricals"]
    
    # Filter categoricals to those present in supervised_features
    present_categoricals = [c for c in categoricals if c in supervised_features]
    
    # Prepare targets
    targets_config = config["targets"]
    targets = {
        "churn": targets_config.get("churn", "churned_30d"),
        "purchase": targets_config.get("purchase", "will_purchase")
    }
    
    # Remove target columns from supervised_features to avoid duplication
    numeric_features = [f for f in supervised_features 
                       if f not in present_categoricals and f not in targets.values()]
    
    logger.info(f"Numeric features: {len(numeric_features)}, Categorical features: {len(present_categoricals)}")
    
    # Verify targets exist in available columns
    existing_targets = {k: v for k, v in targets.items() if v in available_columns}
    missing_targets = {k: v for k, v in targets.items() if v not in available_columns}
    
    if missing_targets:
        logger.warning(f"Targets not found in features.user_features: {missing_targets}")
    
    # Load data from features.user_features
    engine = get_engine()
    
    select_cols = [id_column] + supervised_features + list(existing_targets.values())
    # Deduplicate columns
    select_cols = list(dict.fromkeys(select_cols))
    
    query = f"""
        SELECT {', '.join(select_cols)}
        FROM features.user_features
    """
    
    logger.info("Loading data from features.user_features...")
    df = fetch_df(query, engine)
    logger.info(f"Loaded {len(df)} rows")
    
    # Separate ID, features, and targets
    id_df = df[[id_column]]
    X_numeric = df[numeric_features] if numeric_features else pd.DataFrame(index=df.index)
    X_categorical = df[present_categoricals] if present_categoricals else pd.DataFrame(index=df.index)
    y = df[list(existing_targets.values())] if existing_targets else pd.DataFrame(index=df.index)
    
    # Apply One-Hot Encoding to categorical features
    if not X_categorical.empty:
        ohe_drop = supervised_config.get("ohe_drop", "first")
        ohe_handle_unknown = supervised_config.get("ohe_handle_unknown", "ignore")
        
        logger.info(f"Applying OHE with drop='{ohe_drop}', handle_unknown='{ohe_handle_unknown}'")
        
        encoder = OneHotEncoder(
            drop=ohe_drop,
            handle_unknown=ohe_handle_unknown,
            sparse_output=False
        )
        
        X_encoded = encoder.fit_transform(X_categorical)
        
        # Generate column names for OHE features
        ohe_feature_names = encoder.get_feature_names_out(present_categoricals)
        X_encoded_df = pd.DataFrame(
            X_encoded,
            columns=ohe_feature_names,
            index=X_categorical.index
        )
        
        logger.info(f"OHE created {len(ohe_feature_names)} columns from {len(present_categoricals)} categoricals")
    else:
        X_encoded_df = pd.DataFrame(index=df.index)
    
    # Apply scaling to numeric features (if configured)
    scaler_type = supervised_config.get("scaler", "standard")
    
    if scaler_type != "none" and not X_numeric.empty:
        logger.info(f"Applying '{scaler_type}' scaling to {len(numeric_features)} numeric features")
        
        if scaler_type == "standard":
            scaler = StandardScaler()
        elif scaler_type == "minmax":
            scaler = MinMaxScaler()
        elif scaler_type == "robust":
            scaler = RobustScaler()
        else:
            logger.warning(f"Unknown scaler type '{scaler_type}', skipping scaling")
            scaler = None
        
        if scaler is not None:
            X_scaled = scaler.fit_transform(X_numeric)
            X_scaled_df = pd.DataFrame(
                X_scaled,
                columns=numeric_features,
                index=X_numeric.index
            )
        else:
            X_scaled_df = X_numeric
    else:
        X_scaled_df = X_numeric
        logger.info("No scaling applied (scaler='none' or no numeric features)")
    
    # Concatenate all components: id + scaled numeric + encoded categorical + targets
    final_df = pd.concat([id_df, X_scaled_df, X_encoded_df, y], axis=1)
    
    logger.info(f"Final dataset shape: {final_df.shape}")
    
    # Write back to PostgreSQL
    logger.info("Writing processed.churn_purchase_dataset to PostgreSQL...")
    
    final_df.to_sql(
        name="churn_purchase_dataset",
        con=engine,
        schema="processed",
        if_exists="replace",
        index=False,
        method="multi",
        chunksize=1000
    )
    
    # Create index on id_column
    index_sql = f"""
        CREATE INDEX IF NOT EXISTS ix_processed_churn_purchase_dataset_user_id
        ON processed.churn_purchase_dataset ({id_column})
    """
    execute_sql(index_sql)
    
    logger.success(f"✓ processed.churn_purchase_dataset created with {len(final_df)} rows (Python OHE)")
    
    # Log target distributions if present
    if not y.empty:
        for target_name, target_col in existing_targets.items():
            if target_col in y.columns:
                value_counts = y[target_col].value_counts()
                logger.info(f"Target '{target_name}' ({target_col}) distribution: {value_counts.to_dict()}")


def main():
    """Main entry point for building processed datasets."""
    logger.info("=" * 80)
    logger.info("PHASE 6: Build Processed Datasets")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config()
    
    # Get available columns from features.user_features
    available_columns = get_available_columns("features", "user_features")
    
    # Build clustering dataset
    build_clustering_dataset(config, available_columns)
    
    # Build supervised dataset
    supervised_features_raw = config["datasets"]["supervised_features"]
    supervised_features = expand_wildcards(supervised_features_raw, available_columns)
    
    logger.info(f"Expanded supervised features: {len(supervised_features)} columns")
    
    # Check if SQL OHE is enabled
    preprocessing = config["preprocessing"]
    supervised_config = preprocessing.get("supervised", {})
    ohe_in_sql = supervised_config.get("ohe_in_sql", False)
    
    if ohe_in_sql:
        build_churn_purchase_dataset_sql_ohe(config, available_columns, supervised_features)
    else:
        build_churn_purchase_dataset_python_ohe(config, available_columns, supervised_features)
    
    logger.success("=" * 80)
    logger.success("✓ All processed datasets created successfully")
    logger.success("=" * 80)


if __name__ == "__main__":
    main()

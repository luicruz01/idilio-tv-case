"""
src/segmentation/prepare_clustering_dataset.py

Purpose: Read processed.clustering_dataset from DB and apply any final minor
adjustments (e.g., dropping constant columns, L2 normalization). Re-write the
same table if adjustments are applied; otherwise, no-op with logs.

DB-first approach: all data flows through PostgreSQL.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from loguru import logger
from sklearn.preprocessing import normalize

# Import DB utilities
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from db.engine import get_engine
from db.run_sql import fetch_df, execute_sql


def load_config(path: Path = Path("src/config.yaml")) -> dict:
    """Load YAML configuration from disk."""
    logger.info(f"Loading configuration from {path}")
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    logger.info("Configuration loaded successfully")
    return cfg


def main() -> None:
    """
    Entry point to prepare the clustering dataset.
    
    Process:
    1. Read processed.clustering_dataset from DB
    2. Drop non-numeric columns except id_column
    3. Remove constant-variance columns
    4. Optionally apply L2 normalization
    5. If changes occur, overwrite table + recreate index
    """
    logger.info("=" * 70)
    logger.info("Clustering Dataset Preparation (DB-first)")
    logger.info("=" * 70)
    
    # Load configuration
    cfg = load_config(Path("src/config.yaml"))
    prep_cfg = cfg.get("preprocessing", {})
    clustering_cfg = prep_cfg.get("clustering", {})
    
    # Extract parameters
    id_column = prep_cfg.get("id_column", "user_id")
    variance_threshold = prep_cfg.get("variance_threshold", 0.0)
    normalize_l2 = clustering_cfg.get("normalize_l2", False)
    
    logger.info(f"ID column: {id_column}")
    logger.info(f"Variance threshold: {variance_threshold}")
    logger.info(f"L2 normalization: {normalize_l2}")
    
    # Read data from DB
    logger.info("Reading data from processed.clustering_dataset...")
    engine = get_engine()
    df = fetch_df("SELECT * FROM processed.clustering_dataset;", engine)
    
    logger.info(f"Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    initial_shape = df.shape
    changes_made = False
    
    # 1. Separate ID column from features
    if id_column not in df.columns:
        logger.warning(f"ID column '{id_column}' not found; will use all columns as features")
        ids = None
        feature_cols = df.columns.tolist()
    else:
        ids = df[id_column].copy()
        feature_cols = [col for col in df.columns if col != id_column]
    
    logger.info(f"Feature columns: {len(feature_cols)}")
    
    # 2. Ensure all feature columns are numeric
    df_features = df[feature_cols].copy()
    non_numeric = df_features.select_dtypes(exclude=[np.number]).columns.tolist()
    
    if non_numeric:
        logger.info(f"Dropping {len(non_numeric)} non-numeric columns: {non_numeric}")
        df_features = df_features.select_dtypes(include=[np.number])
        changes_made = True
    
    # 3. Remove constant-variance columns
    if variance_threshold >= 0:
        variances = df_features.var()
        constant_cols = variances[variances <= variance_threshold].index.tolist()
        
        if constant_cols:
            logger.info(f"Dropping {len(constant_cols)} constant-variance columns (var ≤ {variance_threshold}): {constant_cols}")
            df_features = df_features.drop(columns=constant_cols)
            changes_made = True
        else:
            logger.info(f"No constant-variance columns found (threshold: {variance_threshold})")
    
    # 4. Apply L2 normalization if requested
    if normalize_l2:
        logger.info("Applying L2 normalization (row-wise)...")
        # Compute row-wise L2 norm and divide
        norms = np.linalg.norm(df_features.values, axis=1, keepdims=True)
        # Guard against zero norms
        norms = np.where(norms == 0, 1, norms)
        normalized_values = df_features.values / norms
        df_features = pd.DataFrame(
            normalized_values, 
            index=df_features.index, 
            columns=df_features.columns
        )
        changes_made = True
        logger.info("L2 normalization applied")
    else:
        logger.info("L2 normalization not requested; skipping")
    
    # Final validation
    if df_features.shape[1] == 0:
        raise ValueError("No feature columns remaining after processing!")
    
    logger.info(f"Final feature matrix: {df_features.shape[0]:,} rows × {df_features.shape[1]} columns")
    
    # 5. Write back to DB if changes were made
    if changes_made:
        logger.info("Changes detected; overwriting processed.clustering_dataset...")
        
        # Reconstruct full dataframe
        if ids is not None:
            df_final = pd.concat([ids.reset_index(drop=True), df_features.reset_index(drop=True)], axis=1)
        else:
            df_final = df_features
        
        # Write to DB (replace)
        df_final.to_sql(
            "clustering_dataset",
            schema="processed",
            con=engine,
            if_exists="replace",
            index=False,
            method="multi"
        )
        logger.info("Table written successfully")
        
        # Recreate index on id_column
        if id_column in df_final.columns:
            index_sql = f"""
            CREATE INDEX IF NOT EXISTS ix_processed_clustering_dataset_user_id 
            ON processed.clustering_dataset ({id_column});
            """
            execute_sql(index_sql, engine)
            logger.info(f"Index recreated on {id_column}")
        
        logger.info(f"Changes applied: {initial_shape} → {df_final.shape}")
        logger.info(f"  - Removed {initial_shape[1] - df_final.shape[1]} columns")
    else:
        logger.info("No changes needed; dataset already clean")
    
    # Summary
    logger.info("=" * 70)
    logger.info("✅ Clustering dataset preparation complete")
    logger.info(f"   - Final shape: {df_features.shape[0]:,} rows × {df_features.shape[1]} features")
    logger.info(f"   - Variance threshold: {variance_threshold}")
    logger.info(f"   - L2 normalized: {normalize_l2}")
    logger.info(f"   - Changes made: {changes_made}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

"""
src/feature_engineering/aggregate_event_metrics.py

Purpose: Materialize features.user_features table by rendering and executing the 
         user_features.sql.j2 template with parameters from config.yaml

Workflow:
    1. Load configuration from src/config.yaml
    2. Build Jinja2 context with schemas and feature parameters
    3. Render sql/features/user_features.sql.j2 template
    4. Execute CREATE TABLE statement (idempotent with DROP IF EXISTS)
    5. Create indexes for efficient querying
    6. Log row counts and coverage statistics

Dependencies:
    - src/config.yaml: feature engineering parameters
    - sql/features/user_features.sql.j2: Jinja2 SQL template
    - src/db/sql_loader.py: template rendering
    - src/db/run_sql.py: SQL execution
    - src/db/engine.py: database connection
"""

from pathlib import Path
import yaml
from loguru import logger
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from db.sql_loader import render_sql
from db.run_sql import execute_sql, fetch_df
from db.engine import get_engine


def load_config() -> dict:
    """
    Load configuration from src/config.yaml

    Returns:
        Configuration dictionary
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    logger.info(f"Loaded configuration from {config_path}")
    return config


def build_template_params(config: dict) -> dict:
    """
    Build Jinja2 template parameters from configuration

    Args:
        config: Configuration dictionary from config.yaml

    Returns:
        Dictionary with schemas and params for template rendering
    """
    # Schema mappings
    schemas = {
        "raw": "raw",
        "stg": "stg",
        "interim": "interim",
        "features": "features",
        "processed": "processed",
        "analytics": "analytics"
    }
    
    # Feature engineering parameters
    params = {
        "windows_days": config.get("windows_days", [7, 30]),
        "event_counts": config.get("event_counts", []),
        "session_metrics": config.get("session_metrics", []),
        "derived_ratios": config.get("derived_ratios", []),
        "rfm": config.get("rfm", {"recency_days": True, "frequency_days": 30}),
        "monetization_available": config.get("monetization_available", False),
        "profile_categoricals": config.get("profile_categoricals", [])
    }
    
    return {
        "schemas": schemas,
        "params": params
    }


def materialize_user_features(engine=None) -> None:
    """
    Render and execute user_features.sql.j2 to create features.user_features table

    Args:
        engine: SQLAlchemy engine (creates new one if not provided)

    Raises:
        Exception: If template rendering or SQL execution fails
    """
    if engine is None:
        engine = get_engine()
    
    # Load configuration
    logger.info("Loading configuration...")
    config = load_config()
    
    # Build template parameters
    logger.info("Building template parameters...")
    template_context = build_template_params(config)
    
    # Log parameters for debugging
    logger.info(f"Windows: {template_context['params']['windows_days']}")
    logger.info(f"Event types: {template_context['params']['event_counts']}")
    logger.info(f"Monetization available: {template_context['params']['monetization_available']}")
    
    # Render SQL template
    logger.info("Rendering SQL template: sql/features/user_features.sql.j2")
    sql = render_sql("features/user_features.sql.j2", **template_context)
    
    # Execute SQL to create table and indexes
    logger.info("Executing SQL to create features.user_features table...")
    execute_sql(sql, engine)
    logger.success("Table features.user_features created successfully")
    
    # Log summary statistics
    log_summary_stats(engine)


def log_summary_stats(engine) -> None:
    """
    Query and log summary statistics for the created table

    Args:
        engine: SQLAlchemy engine
    """
    logger.info("Querying summary statistics...")
    
    # Row count
    try:
        count_df = fetch_df("SELECT COUNT(*) as row_count FROM features.user_features", engine)
        row_count = count_df.iloc[0]['row_count']
        logger.success(f"Total users in features.user_features: {row_count:,}")
    except Exception as e:
        logger.warning(f"Failed to get row count: {e}")
    
    # Sample of data
    try:
        sample_df = fetch_df("SELECT * FROM features.user_features LIMIT 5", engine)
        logger.info(f"Sample columns: {list(sample_df.columns)}")
        logger.info(f"Sample shape: {sample_df.shape}")
    except Exception as e:
        logger.warning(f"Failed to get sample data: {e}")
    
    # Null coverage for key columns (30-day window features)
    try:
        null_check_sql = """
        SELECT
            COUNT(*) as total_users,
            SUM(CASE WHEN events_30d IS NULL THEN 1 ELSE 0 END) as null_events_30d,
            SUM(CASE WHEN sessions_30d IS NULL OR sessions_30d = 0 THEN 1 ELSE 0 END) as zero_sessions_30d,
            SUM(CASE WHEN rfm_recency_days IS NULL THEN 1 ELSE 0 END) as null_rfm_recency,
            AVG(events_30d)::numeric(10, 2) as avg_events_30d,
            AVG(sessions_30d)::numeric(10, 2) as avg_sessions_30d
        FROM features.user_features
        """
        null_df = fetch_df(null_check_sql, engine)
        
        total = null_df.iloc[0]['total_users']
        logger.info(f"Coverage statistics (n={total:,}):")
        logger.info(f"  - Null events_30d: {null_df.iloc[0]['null_events_30d']} ({null_df.iloc[0]['null_events_30d']/total*100:.1f}%)")
        logger.info(f"  - Zero sessions_30d: {null_df.iloc[0]['zero_sessions_30d']} ({null_df.iloc[0]['zero_sessions_30d']/total*100:.1f}%)")
        logger.info(f"  - Null rfm_recency_days: {null_df.iloc[0]['null_rfm_recency']} ({null_df.iloc[0]['null_rfm_recency']/total*100:.1f}%)")
        logger.info(f"  - Avg events_30d: {null_df.iloc[0]['avg_events_30d']}")
        logger.info(f"  - Avg sessions_30d: {null_df.iloc[0]['avg_sessions_30d']}")
    except Exception as e:
        logger.warning(f"Failed to compute null coverage: {e}")


def main():
    """
    Main entry point for feature engineering pipeline
    """
    logger.info("=" * 80)
    logger.info("FEATURE ENGINEERING: Building features.user_features table")
    logger.info("=" * 80)

    try:
        engine = get_engine()
        materialize_user_features(engine)
        
        logger.success("=" * 80)
        logger.success("Feature engineering completed successfully")
        logger.success("=" * 80)
    except Exception as e:
        logger.error(f"Feature engineering failed: {e}")
        raise


if __name__ == "__main__":
    main()

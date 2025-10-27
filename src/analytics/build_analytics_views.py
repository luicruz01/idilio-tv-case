"""
src/analytics/build_analytics_views.py
Build analytics-layer materialized views and views.

This module orchestrates the creation and refresh of analytics layer objects:
- Materialized views: user_behavior_daily_mv, usage_by_dimension_mv
- Views: cluster_summary, cluster_actions

Idempotent and re-runnable. Uses loguru for logging.
"""
from pathlib import Path
from loguru import logger
import yaml
from sqlalchemy import text

# Try absolute import first (for module execution), fall back to relative (for direct script)
try:
    from src.db.sql_loader import render_sql
    from src.db.run_sql import execute_sql, fetch_df
    from src.db.engine import get_engine
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.db.sql_loader import render_sql
    from src.db.run_sql import execute_sql, fetch_df
    from src.db.engine import get_engine


def load_config() -> dict:
    """
    Load configuration from config.yaml.
    
    Returns:
        Configuration dictionary
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    logger.info(f"Loaded configuration from {config_path}")
    return config


def build_schemas_dict() -> dict:
    """
    Build schemas dictionary for Jinja2 rendering.
    
    Returns:
        Dictionary with schema names
    """
    return {
        "raw": "raw",
        "stg": "stg",
        "interim": "interim",
        "features": "features",
        "processed": "processed",
        "analytics": "analytics"
    }


def refresh_materialized_view(view_name: str, concurrently: bool = True) -> None:
    """
    Refresh a materialized view.
    
    Args:
        view_name: Fully qualified view name (e.g., 'analytics.user_behavior_daily_mv')
        concurrently: If True, use CONCURRENTLY option (requires unique index)
    """
    engine = get_engine()
    concurrent_keyword = "CONCURRENTLY" if concurrently else ""
    refresh_sql = f"REFRESH MATERIALIZED VIEW {concurrent_keyword} {view_name}"
    
    try:
        logger.info(f"Refreshing materialized view: {view_name}")
        with engine.connect() as conn:
            conn.execute(text(refresh_sql))
            conn.commit()
        logger.success(f"✓ Refreshed: {view_name}")
    except Exception as e:
        if concurrently and "unique index" in str(e).lower():
            logger.warning(
                f"CONCURRENT refresh failed (no unique index?), retrying without CONCURRENTLY"
            )
            refresh_materialized_view(view_name, concurrently=False)
        else:
            logger.error(f"Failed to refresh materialized view {view_name}: {e}")
            raise


def get_row_count(table_name: str) -> int:
    """
    Get row count for a table or view.
    
    Args:
        table_name: Fully qualified table/view name
        
    Returns:
        Row count
    """
    try:
        df = fetch_df(f"SELECT COUNT(*) as cnt FROM {table_name}")
        return int(df.iloc[0]['cnt'])
    except Exception as e:
        logger.warning(f"Could not get row count for {table_name}: {e}")
        return -1


def build_user_behavior_daily_mv(schemas: dict, params: dict) -> None:
    """
    Build analytics.user_behavior_daily_mv materialized view.
    
    Args:
        schemas: Schema names dictionary
        params: Parameters for rendering
    """
    logger.info("=" * 70)
    logger.info("Building: analytics.user_behavior_daily_mv")
    logger.info("=" * 70)
    
    # Render SQL
    sql = render_sql(
        "analytics/user_behavior_daily_mv.sql.j2",
        schemas=schemas,
        params=params
    )
    
    # Execute
    execute_sql(sql)
    logger.success("✓ Created materialized view: analytics.user_behavior_daily_mv")
    
    # Refresh
    refresh_materialized_view("analytics.user_behavior_daily_mv", concurrently=False)
    
    # Get row count
    row_count = get_row_count("analytics.user_behavior_daily_mv")
    if row_count >= 0:
        logger.info(f"Row count: {row_count:,}")


def build_usage_by_dimension_mv(schemas: dict, params: dict) -> None:
    """
    Build analytics.usage_by_dimension_mv materialized view.
    
    Args:
        schemas: Schema names dictionary
        params: Parameters for rendering
    """
    logger.info("=" * 70)
    logger.info("Building: analytics.usage_by_dimension_mv")
    logger.info("=" * 70)
    
    # Render SQL
    sql = render_sql(
        "analytics/usage_by_dimension_mv.sql.j2",
        schemas=schemas,
        params=params
    )
    
    # Execute
    execute_sql(sql)
    logger.success("✓ Created materialized view: analytics.usage_by_dimension_mv")
    
    # Refresh
    refresh_materialized_view("analytics.usage_by_dimension_mv", concurrently=False)
    
    # Get row count
    row_count = get_row_count("analytics.usage_by_dimension_mv")
    if row_count >= 0:
        logger.info(f"Row count: {row_count:,}")


def build_cluster_summary(schemas: dict, params: dict) -> None:
    """
    Build analytics.cluster_summary view.
    
    Args:
        schemas: Schema names dictionary
        params: Parameters for rendering
    """
    logger.info("=" * 70)
    logger.info("Building: analytics.cluster_summary")
    logger.info("=" * 70)
    
    # Render SQL
    sql = render_sql(
        "analytics/cluster_summary.sql.j2",
        schemas=schemas,
        params=params
    )
    
    # Execute
    execute_sql(sql)
    logger.success("✓ Created view: analytics.cluster_summary")
    
    # Get row count
    row_count = get_row_count("analytics.cluster_summary")
    if row_count >= 0:
        logger.info(f"Row count: {row_count:,}")


def build_cluster_actions(schemas: dict, params: dict) -> None:
    """
    Build analytics.cluster_actions view.
    
    Args:
        schemas: Schema names dictionary
        params: Parameters for rendering
    """
    logger.info("=" * 70)
    logger.info("Building: analytics.cluster_actions")
    logger.info("=" * 70)
    
    # Render SQL
    sql = render_sql(
        "analytics/cluster_actions.sql.j2",
        schemas=schemas,
        params=params
    )
    
    # Execute
    execute_sql(sql)
    logger.success("✓ Created view: analytics.cluster_actions")
    
    # Get row count
    row_count = get_row_count("analytics.cluster_actions")
    if row_count >= 0:
        logger.info(f"Row count: {row_count:,}")


def main():
    """
    Main orchestration function.
    Build all analytics views in order.
    """
    logger.info("=" * 70)
    logger.info("ANALYTICS LAYER BUILD - START")
    logger.info("=" * 70)
    
    # Load configuration
    config = load_config()
    
    # Build schemas dictionary
    schemas = build_schemas_dict()
    
    # Prepare params for rendering
    params = {
        "event_counts": config.get("event_counts", []),
        "dimensions": config.get("analytics", {}).get("dimensions", []),
        "percentiles": config.get("analytics", {}).get("percentiles", []),
        "top_n_features_per_cluster": config.get("segmentation", {}).get("profiling", {}).get("top_n_features_per_cluster", 10),
        "profile_categoricals": config.get("profile_categoricals", []),
        "cluster_actions": config.get("analytics", {}).get("cluster_actions", {})
    }
    
    logger.info(f"Params: event_counts={len(params['event_counts'])} types")
    logger.info(f"Params: dimensions={params['dimensions']}")
    logger.info(f"Params: percentiles={params['percentiles']}")
    logger.info(f"Params: profile_categoricals={params['profile_categoricals']}")
    logger.info(f"Params: cluster_actions thresholds loaded")
    
    # Build analytics objects in order
    try:
        # 1. User behavior daily MV
        build_user_behavior_daily_mv(schemas, params)
        
        # 2. Usage by dimension MV (depends on user_behavior_daily_mv)
        build_usage_by_dimension_mv(schemas, params)
        
        # 3. Cluster summary VIEW
        build_cluster_summary(schemas, params)
        
        # 4. Cluster actions VIEW (depends on cluster_summary)
        build_cluster_actions(schemas, params)
        
        logger.info("=" * 70)
        logger.success("✓ ANALYTICS LAYER BUILD - COMPLETE")
        logger.info("=" * 70)
        logger.info("Next steps:")
        logger.info("  1. Query MVs: SELECT * FROM analytics.user_behavior_daily_mv LIMIT 10;")
        logger.info("  2. View cluster insights: SELECT * FROM analytics.cluster_actions;")
        logger.info("  3. Refresh MVs periodically: REFRESH MATERIALIZED VIEW analytics.user_behavior_daily_mv;")
        
    except Exception as e:
        logger.error(f"Analytics layer build failed: {e}")
        raise


if __name__ == "__main__":
    main()


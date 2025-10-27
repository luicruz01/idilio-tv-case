"""
src/build_data/merge_users_events.py

Purpose: Render and build the materialized view interim.merged_events, then refresh it concurrently.
Input: stg.events, stg.users (via SQL template)
Output: interim.merged_events (MATERIALIZED VIEW)

This script:
  1. Loads configuration from src/config.yaml
  2. Renders sql/interim/merged_events.sql.j2 with appropriate parameters
  3. Drops and recreates the materialized view
  4. Creates indexes
  5. Refreshes the materialized view concurrently
  6. Reports success metrics
"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import yaml
from loguru import logger

# Import DB utilities
import sys
sys.path.append(str(Path(__file__).parent.parent))

from db.engine import get_engine
from db.sql_loader import render_sql
from db.run_sql import execute_sql, fetch_df, refresh_mat_view


def load_config() -> Dict[str, Any]:
    """
    Load configuration from src/config.yaml.
    
    Returns:
        Configuration dictionary
    """
    config_path = Path(__file__).parent.parent / "config.yaml"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {config_path}")
    return config


def get_schema_names() -> Dict[str, str]:
    """
    Get schema names for template rendering.
    
    Returns:
        Dictionary of schema names
    """
    return {
        'raw': 'raw',
        'stg': 'stg',
        'interim': 'interim',
        'features': 'features',
        'processed': 'processed',
        'analytics': 'analytics'
    }


def build_merged_events(
    lower_bound_ts: str = '2000-01-01',
    upper_bound_offset_days: int = 1,
    accepted_event_types: Optional[List[str]] = None,
    include_orphans: bool = True
) -> None:
    """
    Build interim.merged_events materialized view.
    
    Args:
        lower_bound_ts: Earliest acceptable timestamp (default: '2000-01-01')
        upper_bound_offset_days: Future offset in days for timestamp validation (default: 1)
        accepted_event_types: List of valid event types to filter (None = all types)
        include_orphans: Whether to include events without matching users (default: True)
    """
    logger.info("=" * 80)
    logger.info("Building interim.merged_events materialized view")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config()
    
    # Get accepted event types from config if not provided
    if accepted_event_types is None:
        accepted_event_types = config.get('event_counts', [])
        if accepted_event_types:
            logger.info(f"Using event types from config: {accepted_event_types}")
        else:
            logger.info("No event type filter specified - accepting all event types")
    
    # Prepare template parameters
    schemas = get_schema_names()
    params = {
        'lower_bound_ts': lower_bound_ts,
        'upper_bound_offset_days': upper_bound_offset_days,
        'accepted_event_types': accepted_event_types,
        'include_orphans': include_orphans
    }
    
    logger.info(f"Template parameters:")
    logger.info(f"  - lower_bound_ts: {lower_bound_ts}")
    logger.info(f"  - upper_bound_offset_days: {upper_bound_offset_days}")
    logger.info(f"  - accepted_event_types: {accepted_event_types}")
    logger.info(f"  - include_orphans: {include_orphans}")
    
    # Render SQL template
    logger.info("Rendering SQL template: sql/interim/merged_events.sql.j2")
    sql = render_sql(
        'interim/merged_events.sql.j2',
        schemas=schemas,
        params=params
    )
    
    # Get database engine
    engine = get_engine()
    
    # Execute SQL (drop, create, and create indexes)
    logger.info("Executing SQL to create materialized view and indexes...")
    execute_sql(sql, engine=engine)
    
    # Refresh materialized view concurrently
    # Note: CONCURRENTLY requires a unique index, but we don't have one by default
    # So we'll try concurrent first, fall back to non-concurrent if needed
    logger.info("Refreshing materialized view concurrently...")
    try:
        refresh_mat_view('interim.merged_events', concurrently=True, engine=engine)
    except Exception as e:
        logger.warning(f"Concurrent refresh failed: {e}")
        logger.info("Retrying without CONCURRENTLY...")
        refresh_mat_view('interim.merged_events', concurrently=False, engine=engine)
    
    # Report success metrics
    logger.info("Querying row count and sample statistics...")
    count_df = fetch_df("SELECT COUNT(*) as total_rows FROM interim.merged_events;", engine=engine)
    total_rows = count_df['total_rows'].iloc[0]
    
    # Get sample statistics
    stats_df = fetch_df("""
        SELECT
            COUNT(DISTINCT user_id) as unique_users,
            COUNT(DISTINCT event_type) as unique_event_types,
            MIN(event_timestamp) as earliest_event,
            MAX(event_timestamp) as latest_event,
            COUNT(CASE WHEN country IS NULL THEN 1 END) as orphan_events
        FROM interim.merged_events;
    """, engine=engine)
    
    logger.info("=" * 80)
    logger.info("✓ Successfully built interim.merged_events")
    logger.info("=" * 80)
    logger.info(f"Total rows: {total_rows:,}")
    logger.info(f"Unique users: {stats_df['unique_users'].iloc[0]:,}")
    logger.info(f"Unique event types: {stats_df['unique_event_types'].iloc[0]}")
    logger.info(f"Date range: {stats_df['earliest_event'].iloc[0]} to {stats_df['latest_event'].iloc[0]}")
    logger.info(f"Orphan events (no user match): {stats_df['orphan_events'].iloc[0]:,}")
    logger.info("=" * 80)


if __name__ == "__main__":
    # Run with default parameters
    build_merged_events()

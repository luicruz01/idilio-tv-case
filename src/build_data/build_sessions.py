"""
src/build_data/build_sessions.py

Purpose: Render and build the materialized view interim.sessions, then refresh it concurrently.
Input: interim.merged_events (via SQL template)
Output: interim.sessions (MATERIALIZED VIEW)

This script:
  1. Loads configuration from src/config.yaml (especially session_gap_minutes)
  2. Renders sql/interim/sessions.sql.j2 with appropriate parameters
  3. Drops and recreates the materialized view
  4. Creates indexes
  5. Refreshes the materialized view concurrently
  6. Reports success metrics
"""

from pathlib import Path
from typing import Dict, Any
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


def build_sessions(
    session_gap_minutes: int = None,
    min_events_per_session: int = 1
) -> None:
    """
    Build interim.sessions materialized view.
    
    Args:
        session_gap_minutes: Minutes of inactivity to end a session (reads from config if None)
        min_events_per_session: Minimum events to count as a session (default: 1)
    """
    logger.info("=" * 80)
    logger.info("Building interim.sessions materialized view")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config()
    
    # Get session_gap_minutes from config if not provided
    if session_gap_minutes is None:
        session_gap_minutes = config.get('session_gap_minutes')
        if session_gap_minutes is None:
            raise ValueError("session_gap_minutes not found in config.yaml and not provided as argument")
        logger.info(f"Using session_gap_minutes from config: {session_gap_minutes}")
    
    # Prepare template parameters
    schemas = get_schema_names()
    params = {
        'session_gap_minutes': session_gap_minutes,
        'min_events_per_session': min_events_per_session
    }
    
    logger.info(f"Template parameters:")
    logger.info(f"  - session_gap_minutes: {session_gap_minutes}")
    logger.info(f"  - min_events_per_session: {min_events_per_session}")
    
    # Render SQL template
    logger.info("Rendering SQL template: sql/interim/sessions.sql.j2")
    sql = render_sql(
        'interim/sessions.sql.j2',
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
        refresh_mat_view('interim.sessions', concurrently=True, engine=engine)
    except Exception as e:
        logger.warning(f"Concurrent refresh failed: {e}")
        logger.info("Retrying without CONCURRENTLY...")
        refresh_mat_view('interim.sessions', concurrently=False, engine=engine)
    
    # Report success metrics
    logger.info("Querying row count and sample statistics...")
    count_df = fetch_df("SELECT COUNT(*) as total_sessions FROM interim.sessions;", engine=engine)
    total_sessions = count_df['total_sessions'].iloc[0]
    
    # Get distribution statistics
    stats_df = fetch_df("""
        SELECT
            COUNT(DISTINCT user_id) as unique_users,
            AVG(duration_sec) as avg_duration_sec,
            PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY duration_sec) as median_duration_sec,
            PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_sec) as p95_duration_sec,
            AVG(events_count) as avg_events_per_session,
            MIN(session_start) as earliest_session,
            MAX(session_end) as latest_session
        FROM interim.sessions;
    """, engine=engine)
    
    # Get sessions per user distribution
    sessions_per_user_df = fetch_df("""
        SELECT
            AVG(session_count) as avg_sessions_per_user,
            MAX(session_count) as max_sessions_per_user
        FROM (
            SELECT user_id, COUNT(*) as session_count
            FROM interim.sessions
            GROUP BY user_id
        ) AS user_sessions;
    """, engine=engine)
    
    logger.info("=" * 80)
    logger.info("✓ Successfully built interim.sessions")
    logger.info("=" * 80)
    logger.info(f"Total sessions: {total_sessions:,}")
    logger.info(f"Unique users: {stats_df['unique_users'].iloc[0]:,}")
    logger.info(f"Date range: {stats_df['earliest_session'].iloc[0]} to {stats_df['latest_session'].iloc[0]}")
    logger.info("")
    logger.info("Session duration statistics:")
    logger.info(f"  - Average: {stats_df['avg_duration_sec'].iloc[0]:.2f} seconds")
    logger.info(f"  - Median: {stats_df['median_duration_sec'].iloc[0]:.2f} seconds")
    logger.info(f"  - P95: {stats_df['p95_duration_sec'].iloc[0]:.2f} seconds")
    logger.info("")
    logger.info("Events per session:")
    logger.info(f"  - Average: {stats_df['avg_events_per_session'].iloc[0]:.2f} events")
    logger.info("")
    logger.info("Sessions per user:")
    logger.info(f"  - Average: {sessions_per_user_df['avg_sessions_per_user'].iloc[0]:.2f} sessions")
    logger.info(f"  - Maximum: {sessions_per_user_df['max_sessions_per_user'].iloc[0]} sessions")
    logger.info("=" * 80)


if __name__ == "__main__":
    # Run with default parameters (reads session_gap_minutes from config)
    build_sessions()

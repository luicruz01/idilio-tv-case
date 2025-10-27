"""
src/db/run_sql.py
SQL execution utilities for DDL, DML, and queries.
"""
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine
from loguru import logger

# Try absolute import first (for notebooks), fall back to relative (for scripts)
try:
    from src.db.engine import get_engine
except ImportError:
    from db.engine import get_engine


def execute_sql(sql: str, engine: Engine = None) -> None:
    """
    Execute DDL or DML SQL statements.
    
    Args:
        sql: SQL statement to execute
        engine: SQLAlchemy engine (creates new one if not provided)
    
    Raises:
        Exception: If SQL execution fails
    """
    if engine is None:
        engine = get_engine()
    
    try:
        with engine.connect() as conn:
            # Use autocommit for DDL statements
            conn.execute(text(sql))
            conn.commit()
        logger.info("SQL executed successfully")
    except Exception as e:
        logger.error(f"SQL execution failed: {e}")
        raise


def fetch_df(sql: str, engine: Engine = None) -> pd.DataFrame:
    """
    Execute a SELECT query and return results as a pandas DataFrame.
    
    Args:
        sql: SELECT query to execute
        engine: SQLAlchemy engine (creates new one if not provided)
    
    Returns:
        Query results as DataFrame
    
    Raises:
        Exception: If query execution fails
    """
    if engine is None:
        engine = get_engine()
    
    try:
        df = pd.read_sql(sql, engine)
        logger.info(f"Query returned {len(df)} rows")
        return df
    except Exception as e:
        logger.error(f"Query execution failed: {e}")
        raise


def create_table_as(
    full_name: str,
    sql_select: str,
    if_exists: str = "replace",
    engine: Engine = None
) -> None:
    """
    Create a table from a SELECT query with safe replace semantics.
    
    Args:
        full_name: Fully qualified table name (e.g., 'features.user_features')
        sql_select: SELECT query to populate the table
        if_exists: 'replace' (drop and recreate) or 'fail' (error if exists)
        engine: SQLAlchemy engine (creates new one if not provided)
    
    Raises:
        ValueError: If if_exists is not 'replace' or 'fail'
        Exception: If table creation fails
    """
    if engine is None:
        engine = get_engine()
    
    if if_exists not in ("replace", "fail"):
        raise ValueError("if_exists must be 'replace' or 'fail'")
    
    try:
        with engine.connect() as conn:
            if if_exists == "replace":
                # Drop table if exists
                drop_sql = f"DROP TABLE IF EXISTS {full_name}"
                conn.execute(text(drop_sql))
                logger.info(f"Dropped existing table: {full_name}")
            
            # Create new table
            create_sql = f"CREATE TABLE {full_name} AS {sql_select}"
            conn.execute(text(create_sql))
            conn.commit()
            logger.info(f"Created table: {full_name}")
    except Exception as e:
        logger.error(f"Failed to create table {full_name}: {e}")
        raise


def refresh_mat_view(
    full_name: str,
    concurrently: bool = True,
    engine: Engine = None
) -> None:
    """
    Refresh a materialized view.
    
    Args:
        full_name: Fully qualified materialized view name (e.g., 'interim.sessions')
        concurrently: If True, use CONCURRENTLY option (requires unique index)
        engine: SQLAlchemy engine (creates new one if not provided)
    
    Raises:
        Exception: If refresh fails
    
    Note:
        CONCURRENTLY requires at least one unique index on the materialized view.
        It allows queries to continue reading from the view during refresh.
    """
    if engine is None:
        engine = get_engine()
    
    concurrent_keyword = "CONCURRENTLY" if concurrently else ""
    refresh_sql = f"REFRESH MATERIALIZED VIEW {concurrent_keyword} {full_name}"
    
    try:
        with engine.connect() as conn:
            conn.execute(text(refresh_sql))
            conn.commit()
        logger.info(f"Refreshed materialized view: {full_name}")
    except Exception as e:
        if concurrently and "unique index" in str(e).lower():
            logger.warning(
                f"CONCURRENT refresh failed (no unique index?), retrying without CONCURRENTLY"
            )
            refresh_mat_view(full_name, concurrently=False, engine=engine)
        else:
            logger.error(f"Failed to refresh materialized view {full_name}: {e}")
            raise


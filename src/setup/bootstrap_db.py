"""
src/setup/bootstrap_db.py
Bootstrap the database with schemas, tables, indexes, and initial data load.
"""
from pathlib import Path
from loguru import logger
from src.db.engine import get_engine
from src.db.sql_loader import render_sql
from src.db.run_sql import execute_sql


def get_db_init_root() -> Path:
    """Get the root directory for database initialization scripts."""
    repo_root = Path(__file__).parent.parent.parent
    db_init_root = repo_root / "db" / "init"
    
    if not db_init_root.exists():
        raise FileNotFoundError(f"DB init directory not found at {db_init_root}")
    
    return db_init_root


def execute_init_scripts(engine) -> None:
    """
    Execute database initialization scripts in order.
    
    Note: These scripts are kept as reference DDL. The actual schema is managed
    by Alembic migrations. This function is optional and can be skipped if you
    prefer to rely solely on Alembic.
    
    Args:
        engine: SQLAlchemy engine
    """
    db_init_root = get_db_init_root()
    
    # Execute scripts in order
    init_scripts = [
        "00_schemas.sql",
        "01_tables.sql",
        "02_indexes.sql",
        # Skip 03_roles.sql as it contains only commented examples
    ]
    
    for script_name in init_scripts:
        script_path = db_init_root / script_name
        if not script_path.exists():
            logger.warning(f"Script not found: {script_path}")
            continue
        
        logger.info(f"Executing: {script_name}")
        sql = script_path.read_text()
        execute_sql(sql, engine=engine)


def check_table_has_data(table_name: str, engine) -> bool:
    """
    Check if a table has any data.
    
    Args:
        table_name: Fully qualified table name (e.g., 'raw.users')
        engine: SQLAlchemy engine
    
    Returns:
        True if table has rows, False otherwise
    """
    from sqlalchemy import text
    
    try:
        with engine.connect() as conn:
            result = conn.execute(text(f"SELECT COUNT(*) FROM {table_name}"))
            count = result.scalar()
            return count > 0
    except Exception as e:
        logger.debug(f"Table {table_name} does not exist or is empty: {e}")
        return False


def ingest_raw_data(engine) -> None:
    """
    Load raw data from CSVs using COPY commands.
    
    Idempotency strategy: TRUNCATE tables before COPY if they already have data.
    This ensures a clean slate for each bootstrap run.
    
    Args:
        engine: SQLAlchemy engine
    """
    tables_to_load = [
        ("raw.users", "raw/ingest_users.sql.j2"),
        ("raw.events", "raw/ingest_events.sql.j2"),
    ]
    
    for table_name, template_path in tables_to_load:
        logger.info(f"Loading data into {table_name}")
        
        # Check if table has data and truncate if needed
        if check_table_has_data(table_name, engine):
            logger.info(f"Table {table_name} has existing data, truncating...")
            execute_sql(f"TRUNCATE TABLE {table_name} CASCADE", engine=engine)
        
        # Render and execute COPY command
        try:
            copy_sql = render_sql(template_path)
            execute_sql(copy_sql, engine=engine)
            logger.info(f"Successfully loaded data into {table_name}")
        except Exception as e:
            logger.error(f"Failed to load data into {table_name}: {e}")
            raise


def main():
    """
    Main bootstrap function.
    
    Execution order:
    1. Create database engine
    2. (Optional) Execute init scripts - kept as reference, Alembic manages schema
    3. Load raw data from CSVs
    """
    logger.info("Starting database bootstrap")
    
    try:
        # Create database engine
        engine = get_engine()
        
        # Note: Init scripts are optional if using Alembic exclusively
        # Uncomment the line below to execute them as a supplement to Alembic
        # execute_init_scripts(engine)
        
        # Load raw data
        ingest_raw_data(engine)
        
        logger.info("Database bootstrap completed successfully")
        
    except Exception as e:
        logger.error(f"Bootstrap failed: {e}")
        raise


if __name__ == "__main__":
    main()


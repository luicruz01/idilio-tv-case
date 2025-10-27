"""
src/db/engine.py
Database engine and connection management.
"""
import os
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from dotenv import load_dotenv
from loguru import logger


def get_db_url_from_env() -> str:
    """
    Build PostgreSQL connection URL from environment variables.
    
    Returns:
        Database URL in the format: postgresql+psycopg://user:password@host:port/db
    
    Raises:
        ValueError: If required environment variables are missing
    """
    load_dotenv()
    
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    db = os.getenv("POSTGRES_DB")
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    
    missing = []
    if not host:
        missing.append("POSTGRES_HOST")
    if not port:
        missing.append("POSTGRES_PORT")
    if not db:
        missing.append("POSTGRES_DB")
    if not user:
        missing.append("POSTGRES_USER")
    if not password:
        missing.append("POSTGRES_PASSWORD")
    
    if missing:
        raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    
    return f"postgresql+psycopg://{user}:{password}@{host}:{port}/{db}"


def get_engine(echo: bool = False) -> Engine:
    """
    Create and return a SQLAlchemy engine with reasonable connection pooling.
    
    Args:
        echo: If True, log all SQL statements (default: False)
    
    Returns:
        SQLAlchemy Engine instance
    """
    db_url = get_db_url_from_env()
    
    # Create engine with connection pooling
    engine = create_engine(
        db_url,
        echo=echo,
        pool_size=5,
        max_overflow=10,
        pool_pre_ping=True,  # Verify connections before using
        pool_recycle=3600,   # Recycle connections after 1 hour
    )
    
    logger.info(f"Database engine created for {engine.url.database}")
    
    return engine


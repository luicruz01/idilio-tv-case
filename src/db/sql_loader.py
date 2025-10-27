"""
src/db/sql_loader.py
SQL template rendering utilities.
"""
from pathlib import Path
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from loguru import logger


def get_sql_root() -> Path:
    """
    Get the root directory for SQL templates.
    
    Returns:
        Path to the sql/ directory
    """
    # Assumes src/db/sql_loader.py is two levels below the repo root
    repo_root = Path(__file__).parent.parent.parent
    sql_root = repo_root / "sql"
    
    if not sql_root.exists():
        raise FileNotFoundError(f"SQL directory not found at {sql_root}")
    
    return sql_root


def render_sql(template_path: str, **params) -> str:
    """
    Render a SQL template using Jinja2.
    
    Args:
        template_path: Relative path to template from sql/ directory (e.g., 'raw/ingest_users.sql.j2')
        **params: Template variables to substitute
    
    Returns:
        Rendered SQL string
    
    Raises:
        FileNotFoundError: If template file does not exist
        jinja2.UndefinedError: If required template variables are missing
    
    Example:
        >>> sql = render_sql('raw/ingest_users.sql.j2')
    """
    sql_root = get_sql_root()
    
    # Create Jinja2 environment with strict undefined checking
    env = Environment(
        loader=FileSystemLoader(sql_root),
        undefined=StrictUndefined,  # Fail on undefined variables
        trim_blocks=True,
        lstrip_blocks=True
    )
    
    try:
        template = env.get_template(template_path)
        rendered = template.render(**params)
        logger.debug(f"Rendered template: {template_path}")
        return rendered
    except Exception as e:
        logger.error(f"Failed to render template {template_path}: {e}")
        raise


"""create staging tables users and events

Revision ID: 0bdbcf22dacf
Revises: 9198578fba6b
Create Date: 2025-10-24 21:46:25.396702

This migration creates stg.users and stg.events tables by:
- Rendering the Jinja2 SQL template (sql/stg/users_events_cast.sql.j2)
- Applying transformations: type casting, trimming, timezone normalization
- Creating indexes for efficient querying
- Implementing deduplication logic
- Using DROP/CREATE pattern for idempotency (PostgreSQL doesn't support CREATE OR REPLACE TABLE)
"""
from typing import Sequence, Union
from pathlib import Path
import sys

from alembic import op
import sqlalchemy as sa

# Add project root to path to allow imports from src
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.db.sql_loader import render_sql
from src.utils import load_config


# revision identifiers, used by Alembic.
revision: str = '0bdbcf22dacf'
down_revision: Union[str, Sequence[str], None] = '9198578fba6b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """
    Create staging tables stg.users and stg.events by rendering and executing
    the Jinja2 SQL template with configuration from config.yaml.
    """
    # Load configuration
    config = load_config()
    
    # Prepare schemas context
    schemas = {
        'raw': 'raw',
        'stg': 'stg',
        'interim': 'interim',
        'features': 'features',
        'processed': 'processed',
        'analytics': 'analytics'
    }
    
    # Prepare staging parameters
    params = {
        'lower_bound_ts': '2000-01-01',  # Earliest acceptable timestamp
        'upper_bound_offset_days': 1,     # Allow events up to 1 day in future
        'accepted_event_types': config.get('event_counts', []),  # Valid event types from config
        'input_timezone': 'UTC',          # Source timezone
        'target_timezone': 'UTC',         # Target timezone (normalize to UTC)
        'case_sensitive_ids': False       # Lowercase IDs for consistency
    }
    
    # Render the staging SQL template
    sql = render_sql(
        'stg/users_events_cast.sql.j2',
        schemas=schemas,
        params=params
    )
    
    # Execute the rendered SQL
    op.execute(sql)
    
    print("✅ Successfully created stg.users and stg.events tables with indexes")


def downgrade() -> None:
    """
    Drop staging tables and their indexes.
    """
    # Drop indexes first (good practice, though CASCADE would handle it)
    op.execute("DROP INDEX IF EXISTS stg.ix_stg_events_event_uuid")
    op.execute("DROP INDEX IF EXISTS stg.ix_stg_events_type")
    op.execute("DROP INDEX IF EXISTS stg.ix_stg_events_ts")
    op.execute("DROP INDEX IF EXISTS stg.ix_stg_events_user_id")
    op.execute("DROP INDEX IF EXISTS stg.ix_stg_users_last_active")
    op.execute("DROP INDEX IF EXISTS stg.ix_stg_users_signup")
    op.execute("DROP INDEX IF EXISTS stg.ix_stg_users_user_id")
    
    # Drop tables
    op.execute("DROP TABLE IF EXISTS stg.events CASCADE")
    op.execute("DROP TABLE IF EXISTS stg.users CASCADE")
    
    print("✅ Successfully dropped stg.users and stg.events tables")

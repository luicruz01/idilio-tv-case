"""add all event columns from csv

Revision ID: 9198578fba6b
Revises: e096837a0bea
Create Date: 2025-10-24 21:08:34.810418

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '9198578fba6b'
down_revision: Union[str, Sequence[str], None] = 'e096837a0bea'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add all event columns from CSV."""
    op.execute("""
        ALTER TABLE raw.events
        ADD COLUMN IF NOT EXISTS id TEXT,
        ADD COLUMN IF NOT EXISTS show_id TEXT,
        ADD COLUMN IF NOT EXISTS episode_id TEXT,
        ADD COLUMN IF NOT EXISTS received_at TIMESTAMPTZ,
        ADD COLUMN IF NOT EXISTS source TEXT,
        ADD COLUMN IF NOT EXISTS device_id TEXT,
        ADD COLUMN IF NOT EXISTS session_id TEXT,
        ADD COLUMN IF NOT EXISTS country TEXT,
        ADD COLUMN IF NOT EXISTS app_version TEXT,
        ADD COLUMN IF NOT EXISTS os TEXT,
        ADD COLUMN IF NOT EXISTS schema_version TEXT,
        ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ,
        ADD COLUMN IF NOT EXISTS properties JSONB
    """)


def downgrade() -> None:
    """Downgrade schema."""
    pass

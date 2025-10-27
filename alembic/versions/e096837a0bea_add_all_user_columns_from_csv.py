"""add all user columns from csv

Revision ID: e096837a0bea
Revises: 80114409a57a
Create Date: 2025-10-24 21:07:22.699081

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'e096837a0bea'
down_revision: Union[str, Sequence[str], None] = '80114409a57a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add missing columns to raw.users table."""
    op.execute("""
        ALTER TABLE raw.users
        ADD COLUMN IF NOT EXISTS gender TEXT,
        ADD COLUMN IF NOT EXISTS os_version TEXT,
        ADD COLUMN IF NOT EXISTS app_version TEXT,
        ADD COLUMN IF NOT EXISTS acquisition_channel TEXT,
        ADD COLUMN IF NOT EXISTS churned_30d INTEGER,
        ADD COLUMN IF NOT EXISTS sessions_7d INTEGER,
        ADD COLUMN IF NOT EXISTS views INTEGER,
        ADD COLUMN IF NOT EXISTS likes INTEGER,
        ADD COLUMN IF NOT EXISTS avg_watch_time_sec NUMERIC,
        ADD COLUMN IF NOT EXISTS credits_purchased INTEGER,
        ADD COLUMN IF NOT EXISTS credits_spent INTEGER,
        ADD COLUMN IF NOT EXISTS episodes_completed INTEGER,
        ADD COLUMN IF NOT EXISTS top_show_id TEXT,
        ADD COLUMN IF NOT EXISTS top_show_title TEXT,
        ADD COLUMN IF NOT EXISTS top_show_genre TEXT,
        ADD COLUMN IF NOT EXISTS top_show_launch_date DATE,
        ADD COLUMN IF NOT EXISTS top_show_episode_count INTEGER
    """)


def downgrade() -> None:
    """Remove the added columns."""
    op.execute("""
        ALTER TABLE raw.users
        DROP COLUMN IF EXISTS gender,
        DROP COLUMN IF EXISTS os_version,
        DROP COLUMN IF EXISTS app_version,
        DROP COLUMN IF EXISTS acquisition_channel,
        DROP COLUMN IF EXISTS churned_30d,
        DROP COLUMN IF EXISTS sessions_7d,
        DROP COLUMN IF EXISTS views,
        DROP COLUMN IF EXISTS likes,
        DROP COLUMN IF EXISTS avg_watch_time_sec,
        DROP COLUMN IF EXISTS credits_purchased,
        DROP COLUMN IF EXISTS credits_spent,
        DROP COLUMN IF EXISTS episodes_completed,
        DROP COLUMN IF EXISTS top_show_id,
        DROP COLUMN IF EXISTS top_show_title,
        DROP COLUMN IF EXISTS top_show_genre,
        DROP COLUMN IF EXISTS top_show_launch_date,
        DROP COLUMN IF EXISTS top_show_episode_count
    """)

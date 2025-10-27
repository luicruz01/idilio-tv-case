"""initial schema setup

Revision ID: 80114409a57a
Revises: 
Create Date: 2025-10-24 20:54:08.775669

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '80114409a57a'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema: Create all base schemas, tables, and indexes."""
    
    # Create schemas
    op.execute("CREATE SCHEMA IF NOT EXISTS raw")
    op.execute("CREATE SCHEMA IF NOT EXISTS stg")
    op.execute("CREATE SCHEMA IF NOT EXISTS interim")
    op.execute("CREATE SCHEMA IF NOT EXISTS features")
    op.execute("CREATE SCHEMA IF NOT EXISTS processed")
    op.execute("CREATE SCHEMA IF NOT EXISTS analytics")
    
    # Create raw.users table
    op.execute("""
        CREATE TABLE IF NOT EXISTS raw.users (
            user_id TEXT PRIMARY KEY,
            signup_date TIMESTAMPTZ,
            last_active_date TIMESTAMPTZ,
            country TEXT,
            subscription_type TEXT,
            device TEXT,
            language TEXT,
            age INTEGER
        )
    """)
    
    # Add comments to users table
    op.execute("COMMENT ON TABLE raw.users IS 'Raw user demographic and subscription data loaded from CSV'")
    op.execute("COMMENT ON COLUMN raw.users.user_id IS 'Unique identifier for each user'")
    op.execute("COMMENT ON COLUMN raw.users.signup_date IS 'Timestamp when user signed up'")
    op.execute("COMMENT ON COLUMN raw.users.last_active_date IS 'Last recorded activity timestamp'")
    op.execute("COMMENT ON COLUMN raw.users.subscription_type IS 'User subscription tier'")
    
    # Create raw.events table
    op.execute("""
        CREATE TABLE IF NOT EXISTS raw.events (
            event_id SERIAL PRIMARY KEY,
            user_id TEXT NOT NULL,
            event_type TEXT NOT NULL,
            event_timestamp TIMESTAMPTZ NOT NULL,
            event_uuid UUID
        )
    """)
    
    # Add comments to events table
    op.execute("COMMENT ON TABLE raw.events IS 'Raw behavioral events loaded from CSV'")
    op.execute("COMMENT ON COLUMN raw.events.event_id IS 'Auto-generated surrogate key'")
    op.execute("COMMENT ON COLUMN raw.events.user_id IS 'Foreign key to users table'")
    op.execute("COMMENT ON COLUMN raw.events.event_type IS 'Type of event (play, pause, search, etc.)'")
    op.execute("COMMENT ON COLUMN raw.events.event_timestamp IS 'Timestamp when event occurred'")
    op.execute("COMMENT ON COLUMN raw.events.event_uuid IS 'Optional unique identifier for deduplication'")
    
    # Create indexes
    # Users table indexes
    op.execute("CREATE INDEX IF NOT EXISTS idx_users_user_id ON raw.users(user_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_users_signup_date ON raw.users(signup_date)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_users_last_active_date ON raw.users(last_active_date)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_users_country ON raw.users(country)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_users_subscription_type ON raw.users(subscription_type)")
    
    # Events table indexes
    op.execute("CREATE INDEX IF NOT EXISTS idx_events_user_id ON raw.events(user_id)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_events_event_timestamp ON raw.events(event_timestamp)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_events_event_type ON raw.events(event_type)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_events_user_timestamp ON raw.events(user_id, event_timestamp)")
    op.execute("CREATE INDEX IF NOT EXISTS idx_events_type_timestamp ON raw.events(event_type, event_timestamp)")
    
    # Unique constraint on event_uuid
    op.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_events_event_uuid 
        ON raw.events(event_uuid) 
        WHERE event_uuid IS NOT NULL
    """)


def downgrade() -> None:
    """Downgrade schema: Drop all tables and schemas."""
    
    # Drop tables
    op.execute("DROP TABLE IF EXISTS raw.events CASCADE")
    op.execute("DROP TABLE IF EXISTS raw.users CASCADE")
    
    # Drop schemas
    op.execute("DROP SCHEMA IF EXISTS analytics CASCADE")
    op.execute("DROP SCHEMA IF EXISTS processed CASCADE")
    op.execute("DROP SCHEMA IF EXISTS features CASCADE")
    op.execute("DROP SCHEMA IF EXISTS interim CASCADE")
    op.execute("DROP SCHEMA IF EXISTS stg CASCADE")
    op.execute("DROP SCHEMA IF EXISTS raw CASCADE")

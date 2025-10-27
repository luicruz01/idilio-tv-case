-- db/init/01_tables.sql
-- Purpose: Create base tables for raw data ingestion
-- Idempotent: Safe to run multiple times

-- Users table: demographic and subscription data
CREATE TABLE IF NOT EXISTS raw.users (
    user_id TEXT PRIMARY KEY,
    signup_date TIMESTAMPTZ,
    last_active_date TIMESTAMPTZ,
    country TEXT,
    subscription_type TEXT,
    device TEXT,
    language TEXT,
    age INTEGER
);

COMMENT ON TABLE raw.users IS 'Raw user demographic and subscription data loaded from CSV';
COMMENT ON COLUMN raw.users.user_id IS 'Unique identifier for each user';
COMMENT ON COLUMN raw.users.signup_date IS 'Timestamp when user signed up';
COMMENT ON COLUMN raw.users.last_active_date IS 'Last recorded activity timestamp';
COMMENT ON COLUMN raw.users.subscription_type IS 'User subscription tier';

-- Events table: behavioral event data
CREATE TABLE IF NOT EXISTS raw.events (
    event_id SERIAL PRIMARY KEY,
    user_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    event_timestamp TIMESTAMPTZ NOT NULL,
    event_uuid UUID
);

COMMENT ON TABLE raw.events IS 'Raw behavioral events loaded from CSV';
COMMENT ON COLUMN raw.events.event_id IS 'Auto-generated surrogate key';
COMMENT ON COLUMN raw.events.user_id IS 'Foreign key to users table';
COMMENT ON COLUMN raw.events.event_type IS 'Type of event (play, pause, search, etc.)';
COMMENT ON COLUMN raw.events.event_timestamp IS 'Timestamp when event occurred';
COMMENT ON COLUMN raw.events.event_uuid IS 'Optional unique identifier for deduplication';

-- Add unique constraint on event_uuid if present
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_event_uuid 
ON raw.events(event_uuid) 
WHERE event_uuid IS NOT NULL;


-- db/init/02_indexes.sql
-- Purpose: Create performance indexes for common query patterns
-- Idempotent: Safe to run multiple times

-- Users table indexes
CREATE INDEX IF NOT EXISTS idx_users_user_id ON raw.users(user_id);
CREATE INDEX IF NOT EXISTS idx_users_signup_date ON raw.users(signup_date);
CREATE INDEX IF NOT EXISTS idx_users_last_active_date ON raw.users(last_active_date);
CREATE INDEX IF NOT EXISTS idx_users_country ON raw.users(country);
CREATE INDEX IF NOT EXISTS idx_users_subscription_type ON raw.users(subscription_type);

-- Events table indexes
CREATE INDEX IF NOT EXISTS idx_events_user_id ON raw.events(user_id);
CREATE INDEX IF NOT EXISTS idx_events_event_timestamp ON raw.events(event_timestamp);
CREATE INDEX IF NOT EXISTS idx_events_event_type ON raw.events(event_type);

-- Composite index for common query patterns
CREATE INDEX IF NOT EXISTS idx_events_user_timestamp 
ON raw.events(user_id, event_timestamp);

CREATE INDEX IF NOT EXISTS idx_events_type_timestamp 
ON raw.events(event_type, event_timestamp);


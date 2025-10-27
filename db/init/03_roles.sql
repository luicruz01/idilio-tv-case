-- db/init/03_roles.sql
-- Purpose: Example role definitions for production environments
-- NOTE: These are commented out for local development
-- Uncomment and customize for production deployments

/*
-- Read-only role for analytics and BI tools
CREATE ROLE IF NOT EXISTS idilio_readonly;

GRANT CONNECT ON DATABASE idilio TO idilio_readonly;
GRANT USAGE ON SCHEMA raw, stg, interim, features, processed, analytics TO idilio_readonly;

-- Grant SELECT on all existing tables
GRANT SELECT ON ALL TABLES IN SCHEMA raw TO idilio_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA interim TO idilio_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA features TO idilio_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA processed TO idilio_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA analytics TO idilio_readonly;

-- Grant SELECT on future tables
ALTER DEFAULT PRIVILEGES IN SCHEMA raw GRANT SELECT ON TABLES TO idilio_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA interim GRANT SELECT ON TABLES TO idilio_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA features GRANT SELECT ON TABLES TO idilio_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA processed GRANT SELECT ON TABLES TO idilio_readonly;
ALTER DEFAULT PRIVILEGES IN SCHEMA analytics GRANT SELECT ON TABLES TO idilio_readonly;

-- Read-write role for ETL processes
CREATE ROLE IF NOT EXISTS idilio_etl;

GRANT CONNECT ON DATABASE idilio TO idilio_etl;
GRANT USAGE, CREATE ON SCHEMA raw, stg, interim, features, processed TO idilio_etl;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA raw TO idilio_etl;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA stg TO idilio_etl;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA interim TO idilio_etl;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA features TO idilio_etl;
GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA processed TO idilio_etl;

-- Example user assignments
-- CREATE USER analyst_user WITH PASSWORD 'secure_password';
-- GRANT idilio_readonly TO analyst_user;
-- 
-- CREATE USER etl_service WITH PASSWORD 'secure_password';
-- GRANT idilio_etl TO etl_service;
*/


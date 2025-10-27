-- db/init/00_schemas.sql
-- Purpose: Create database schemas for organizing data layers
-- Idempotent: Safe to run multiple times

-- Raw data layer: untransformed data loaded directly from CSVs
CREATE SCHEMA IF NOT EXISTS raw;

-- Staging layer: temporary transformations and data validation
CREATE SCHEMA IF NOT EXISTS stg;

-- Interim layer: materialized views for intermediate aggregations
CREATE SCHEMA IF NOT EXISTS interim;

-- Features layer: engineered features stored as tables
CREATE SCHEMA IF NOT EXISTS features;

-- Processed layer: final datasets ready for modeling
CREATE SCHEMA IF NOT EXISTS processed;

-- Analytics layer: business intelligence views and aggregations
CREATE SCHEMA IF NOT EXISTS analytics;


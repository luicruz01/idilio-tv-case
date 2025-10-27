"""
src/main.py
End-to-end orchestrator for the Postgres-first analytics pipeline.

Usage:
    python -m src.main --only all
    python -m src.main --only raw
    python -m src.main --from-phase interim --to-phase analytics
    python -m src.main --only all --skip models,evaluation --dry-run
    python -m src.main --only infra --log-level DEBUG
"""
import sys
import os
import argparse
import time
from pathlib import Path
from typing import List, Dict, Optional, Set
from loguru import logger
from sqlalchemy import text
from dotenv import load_dotenv

# Import database utilities
from src.db.engine import get_engine, get_db_url_from_env
from src.db.run_sql import fetch_df

# Import phase modules
from src.setup import bootstrap_db
from src.build_data import merge_users_events, build_sessions
from src.feature_engineering import aggregate_event_metrics, select_features
from src.segmentation import prepare_clustering_dataset, segment_users
from src.modeling import train_predictive_models, create_synthetic_targets
from src.evaluation import evaluate_segmentation, evaluate_models
from src.analytics import build_analytics_views as build_analytics_views_main
from src.utils import load_config


# Canonical phase order
PHASE_ORDER = [
    "infra",
    "raw",
    "stg",
    "interim",
    "features",
    "processed",
    "segmentation",
    "models",
    "evaluation",
    "analytics",
    "kpis"
]


class PipelineOrchestrator:
    """Orchestrates the end-to-end analytics pipeline execution."""
    
    def __init__(self, dry_run: bool = False, log_level: str = "INFO"):
        """
        Initialize orchestrator.
        
        Args:
            dry_run: If True, log actions without executing
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.dry_run = dry_run
        self.log_level = log_level
        self.config = None
        self.engine = None
        self.phase_timings: Dict[str, float] = {}
        
        # Configure logger
        logger.remove()  # Remove default handler
        logger.add(
            sys.stderr,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
            level=log_level
        )
    
    def validate_environment(self) -> bool:
        """
        Validate environment setup and DB connectivity.
        
        Returns:
            True if environment is valid
        """
        logger.info("=" * 80)
        logger.info("VALIDATING ENVIRONMENT")
        logger.info("=" * 80)
        
        # Check .env file
        env_path = Path(".env")
        if not env_path.exists():
            logger.error(".env file not found!")
            logger.error("Please create .env with required PostgreSQL credentials")
            return False
        
        logger.info(f"✓ .env file exists: {env_path.absolute()}")
        
        # Load environment variables from .env file
        load_dotenv(env_path)
        logger.info("✓ Environment variables loaded from .env")
        
        # Check required environment variables (without logging values)
        required_vars = ["POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD"]
        missing_vars = []
        
        for var in required_vars:
            if os.getenv(var):
                logger.info(f"✓ Environment variable present: {var}")
            else:
                missing_vars.append(var)
                logger.error(f"✗ Environment variable missing: {var}")
        
        if missing_vars:
            logger.error(f"Missing required environment variables: {', '.join(missing_vars)}")
            return False
        
        # Test DB connectivity
        if not self.dry_run:
            try:
                logger.info("Testing database connectivity...")
                self.engine = get_engine()
                
                with self.engine.connect() as conn:
                    result = conn.execute(text("SELECT 1 as test"))
                    row = result.fetchone()
                    if row[0] == 1:
                        logger.success("✓ Database connection successful")
                    else:
                        logger.error("✗ Database connection test failed")
                        return False
                
                # Query database version
                with self.engine.connect() as conn:
                    result = conn.execute(text("SELECT version()"))
                    version = result.fetchone()[0]
                    logger.info(f"PostgreSQL version: {version.split(',')[0]}")
                    
            except Exception as e:
                logger.error(f"✗ Database connection failed: {e}")
                return False
        else:
            logger.info("(Dry-run mode: skipping actual DB connection test)")
        
        # Load configuration
        try:
            self.config = load_config()
            logger.success("✓ Configuration loaded successfully")
        except Exception as e:
            logger.error(f"✗ Failed to load config.yaml: {e}")
            return False
        
        logger.info("=" * 80)
        logger.success("✓ Environment validation complete")
        logger.info("=" * 80)
        
        return True
    
    def run_phase_infra(self) -> None:
        """
        INFRA phase: Environment checks and manual setup recommendations.
        """
        logger.info("=" * 80)
        logger.info("PHASE: INFRA (Infrastructure Setup)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would validate environment and display setup commands")
            return
        
        # Environment validation is already done in main, so just display recommendations
        logger.info("")
        logger.info("📋 MANUAL SETUP COMMANDS (run these manually if not already done):")
        logger.info("=" * 80)
        logger.info("")
        logger.info("1. Start PostgreSQL with Docker Compose:")
        logger.info("   $ docker compose up -d")
        logger.info("")
        logger.info("2. Apply Alembic migrations:")
        logger.info("   $ alembic upgrade head")
        logger.info("")
        logger.info("=" * 80)
        
        # Check Alembic current version
        try:
            from alembic.config import Config
            from alembic.script import ScriptDirectory
            from alembic.runtime.migration import MigrationContext
            
            alembic_cfg = Config("alembic.ini")
            script = ScriptDirectory.from_config(alembic_cfg)
            
            with self.engine.connect() as conn:
                context = MigrationContext.configure(conn)
                current_rev = context.get_current_revision()
                
                if current_rev:
                    logger.info(f"✓ Current Alembic revision: {current_rev}")
                    
                    # Check if up to date
                    head_rev = script.get_current_head()
                    if current_rev == head_rev:
                        logger.success("✓ Database schema is up to date")
                    else:
                        logger.warning(f"⚠ Database schema outdated. Head revision: {head_rev}")
                        logger.warning("  Run: alembic upgrade head")
                else:
                    logger.warning("⚠ No Alembic revision applied yet")
                    logger.warning("  Run: alembic upgrade head")
        except Exception as e:
            logger.warning(f"Could not check Alembic version: {e}")
        
        logger.info("=" * 80)
        logger.success("✓ INFRA phase complete")
        logger.info("=" * 80)
    
    def run_phase_raw(self) -> None:
        """
        RAW phase: Load raw data from CSVs into raw.users and raw.events.
        """
        logger.info("=" * 80)
        logger.info("PHASE: RAW (Raw Data Ingestion)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would execute:")
            logger.info("  - Module: src.setup.bootstrap_db.main()")
            logger.info("  - SQL Templates: sql/raw/ingest_users.sql.j2, sql/raw/ingest_events.sql.j2")
            logger.info("  - Actions: TRUNCATE + COPY FROM CSV")
            return
        
        try:
            # Call bootstrap_db.main() which handles init scripts and raw data loading
            bootstrap_db.main()
            
            # Log row counts
            logger.info("")
            logger.info("Verifying raw data load...")
            
            users_count = fetch_df("SELECT COUNT(*) as cnt FROM raw.users", self.engine).iloc[0]['cnt']
            events_count = fetch_df("SELECT COUNT(*) as cnt FROM raw.events", self.engine).iloc[0]['cnt']
            
            logger.success(f"✓ raw.users: {users_count:,} rows")
            logger.success(f"✓ raw.events: {events_count:,} rows")
            
        except Exception as e:
            logger.error(f"✗ RAW phase failed: {e}")
            raise
        
        logger.info("=" * 80)
        logger.success("✓ RAW phase complete")
        logger.info("=" * 80)
    
    def run_phase_stg(self) -> None:
        """
        STG phase: Verify staging tables exist (created by Alembic migrations).
        """
        logger.info("=" * 80)
        logger.info("PHASE: STG (Staging Tables)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would verify:")
            logger.info("  - Alembic migration: 0bdbcf22dacf (create staging tables)")
            logger.info("  - SQL Template: sql/stg/users_events_cast.sql.j2")
            logger.info("  - Tables: stg.users, stg.events")
            return
        
        logger.info("Staging tables are managed by Alembic migrations")
        logger.info("Migration: 0bdbcf22dacf_create_staging_tables_users_and_events.py")
        logger.info("")
        
        try:
            # Verify tables exist and log row counts
            users_count = fetch_df("SELECT COUNT(*) as cnt FROM stg.users", self.engine).iloc[0]['cnt']
            events_count = fetch_df("SELECT COUNT(*) as cnt FROM stg.events", self.engine).iloc[0]['cnt']
            
            logger.success(f"✓ stg.users exists: {users_count:,} rows")
            logger.success(f"✓ stg.events exists: {events_count:,} rows")
            
        except Exception as e:
            logger.error(f"✗ Staging tables not found or empty: {e}")
            logger.error("Run: alembic upgrade head")
            raise
        
        logger.info("=" * 80)
        logger.success("✓ STG phase complete")
        logger.info("=" * 80)
    
    def run_phase_interim(self) -> None:
        """
        INTERIM phase: Build interim.merged_events and interim.sessions MVs.
        """
        logger.info("=" * 80)
        logger.info("PHASE: INTERIM (Intermediate Materialized Views)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would execute:")
            logger.info("  - Module: src.build_data.merge_users_events.build_merged_events()")
            logger.info("    SQL Template: sql/interim/merged_events.sql.j2")
            logger.info("  - Module: src.build_data.build_sessions.build_sessions()")
            logger.info("    SQL Template: sql/interim/sessions.sql.j2")
            logger.info("  - Actions: CREATE MATERIALIZED VIEW + REFRESH")
            return
        
        try:
            # Build merged_events
            logger.info("")
            logger.info("Building interim.merged_events...")
            merge_users_events.build_merged_events()
            
            # Build sessions
            logger.info("")
            logger.info("Building interim.sessions...")
            build_sessions.build_sessions()
            
            # Summary
            logger.info("")
            logger.info("Verifying interim tables...")
            merged_count = fetch_df("SELECT COUNT(*) as cnt FROM interim.merged_events", self.engine).iloc[0]['cnt']
            sessions_count = fetch_df("SELECT COUNT(*) as cnt FROM interim.sessions", self.engine).iloc[0]['cnt']
            
            logger.success(f"✓ interim.merged_events: {merged_count:,} rows")
            logger.success(f"✓ interim.sessions: {sessions_count:,} rows")
            
        except Exception as e:
            logger.error(f"✗ INTERIM phase failed: {e}")
            raise
        
        logger.info("=" * 80)
        logger.success("✓ INTERIM phase complete")
        logger.info("=" * 80)
    
    def run_phase_features(self) -> None:
        """
        FEATURES phase: Build features.user_features table and add synthetic targets.
        """
        logger.info("=" * 80)
        logger.info("PHASE: FEATURES (User Feature Engineering)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would execute:")
            logger.info("  - Module: src.feature_engineering.aggregate_event_metrics.materialize_user_features()")
            logger.info("    SQL Template: sql/features/user_features.sql.j2")
            logger.info("  - Actions: CREATE TABLE + CREATE INDEXES")
            logger.info("  - Module: src.modeling.create_synthetic_targets.main()")
            logger.info("    Actions: Add churned_30d and will_purchase columns (synthetic)")
            return
        
        try:
            # Build base features
            aggregate_event_metrics.materialize_user_features(self.engine)
            
            # Get column count
            col_count_df = fetch_df("""
                SELECT COUNT(*) as cnt 
                FROM information_schema.columns 
                WHERE table_schema = 'features' AND table_name = 'user_features'
            """, self.engine)
            col_count = col_count_df.iloc[0]['cnt']
            
            row_count = fetch_df("SELECT COUNT(*) as cnt FROM features.user_features", self.engine).iloc[0]['cnt']
            
            logger.success(f"✓ features.user_features: {row_count:,} rows × {col_count} columns")
            
            # Add synthetic targets for demonstration
            logger.info("")
            logger.info("Creating synthetic target variables...")
            logger.warning("Note: Synthetic targets for demonstration - not real outcomes")
            
            create_synthetic_targets.main()
            
            # Verify targets were added
            targets_df = fetch_df("""
                SELECT 
                    AVG(churned_30d) as churn_rate,
                    AVG(will_purchase) as purchase_rate
                FROM features.user_features
                WHERE churned_30d IS NOT NULL
            """, self.engine)
            
            if len(targets_df) > 0 and not targets_df.iloc[0].isna().all():
                churn_rate = targets_df.iloc[0]['churn_rate']
                purchase_rate = targets_df.iloc[0]['purchase_rate']
                logger.success(f"✓ Synthetic targets added: churn={churn_rate:.1%}, purchase={purchase_rate:.1%}")
            else:
                logger.warning("⚠ Could not verify synthetic targets")
            
        except Exception as e:
            logger.error(f"✗ FEATURES phase failed: {e}")
            raise
        
        logger.info("=" * 80)
        logger.success("✓ FEATURES phase complete")
        logger.info("=" * 80)
    
    def run_phase_processed(self) -> None:
        """
        PROCESSED phase: Build processed.clustering_dataset and processed.churn_purchase_dataset.
        """
        logger.info("=" * 80)
        logger.info("PHASE: PROCESSED (ML-Ready Datasets)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would execute:")
            logger.info("  - Module: src.feature_engineering.select_features.main()")
            logger.info("    SQL Templates: sql/processed/clustering_dataset.sql.j2, sql/processed/churn_purchase_dataset.sql.j2")
            logger.info("  - Actions: Feature selection, scaling, encoding")
            return
        
        try:
            select_features.main()
            
            # Verify outputs
            logger.info("")
            logger.info("Verifying processed datasets...")
            
            clustering_count = fetch_df("SELECT COUNT(*) as cnt FROM processed.clustering_dataset", self.engine).iloc[0]['cnt']
            logger.success(f"✓ processed.clustering_dataset: {clustering_count:,} rows")
            
            churn_count = fetch_df("SELECT COUNT(*) as cnt FROM processed.churn_purchase_dataset", self.engine).iloc[0]['cnt']
            
            # Check for target columns
            target_cols = []
            targets = self.config.get("targets", {})
            for target_name, target_col in targets.items():
                try:
                    col_exists = fetch_df(f"""
                        SELECT COUNT(*) as cnt 
                        FROM information_schema.columns 
                        WHERE table_schema = 'processed' 
                          AND table_name = 'churn_purchase_dataset'
                          AND column_name = '{target_col}'
                    """, self.engine).iloc[0]['cnt']
                    
                    if col_exists > 0:
                        target_cols.append(target_col)
                except:
                    pass
            
            logger.success(f"✓ processed.churn_purchase_dataset: {churn_count:,} rows")
            if target_cols:
                logger.info(f"  Target columns present: {', '.join(target_cols)}")
            
        except Exception as e:
            logger.error(f"✗ PROCESSED phase failed: {e}")
            raise
        
        logger.info("=" * 80)
        logger.success("✓ PROCESSED phase complete")
        logger.info("=" * 80)
    
    def run_phase_segmentation(self) -> None:
        """
        SEGMENTATION phase: Cluster users and generate profiles.
        """
        logger.info("=" * 80)
        logger.info("PHASE: SEGMENTATION (User Clustering)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would execute:")
            logger.info("  - Module: src.segmentation.prepare_clustering_dataset.main() (optional)")
            logger.info("  - Module: src.segmentation.segment_users.main()")
            logger.info("  - Outputs: processed.cluster_labels, processed.cluster_profiles")
            logger.info("  - Figures: reports/figures/5_clusters/")
            return
        
        try:
            # Optional: prepare clustering dataset (L2 norm, drop constants, etc.)
            logger.info("Preparing clustering dataset...")
            prepare_clustering_dataset.main()
            
            # Segment users
            logger.info("")
            logger.info("Segmenting users...")
            segment_users.main()
            
            # Verify outputs
            logger.info("")
            logger.info("Verifying segmentation outputs...")
            
            labels_count = fetch_df("SELECT COUNT(*) as cnt FROM processed.cluster_labels", self.engine).iloc[0]['cnt']
            profiles_count = fetch_df("SELECT COUNT(*) as cnt FROM processed.cluster_profiles", self.engine).iloc[0]['cnt']
            
            logger.success(f"✓ processed.cluster_labels: {labels_count:,} rows")
            logger.success(f"✓ processed.cluster_profiles: {profiles_count:,} rows")
            
            # List generated figures
            fig_dir = Path("reports/figures/5_clusters")
            if fig_dir.exists():
                figures = list(fig_dir.glob("*.png"))
                logger.info(f"✓ Generated {len(figures)} figures in {fig_dir}/")
                for fig in sorted(figures)[:5]:  # Show first 5
                    logger.info(f"  - {fig.name}")
                if len(figures) > 5:
                    logger.info(f"  ... and {len(figures) - 5} more")
            
        except Exception as e:
            logger.error(f"✗ SEGMENTATION phase failed: {e}")
            raise
        
        logger.info("=" * 80)
        logger.success("✓ SEGMENTATION phase complete")
        logger.info("=" * 80)
    
    def run_phase_models(self) -> None:
        """
        MODELS phase: Train predictive models (churn, purchase).
        """
        logger.info("=" * 80)
        logger.info("PHASE: MODELS (Supervised Predictive Modeling)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would execute:")
            logger.info("  - Module: src.modeling.train_predictive_models.main(save_models=False)")
            logger.info("  - Models: Logistic Regression, Random Forest")
            logger.info("  - Figures: reports/figures/6_models/")
            return
        
        try:
            train_predictive_models.main(save_models=False)
            
            # List generated figures
            logger.info("")
            fig_dir = Path("reports/figures/6_models")
            if fig_dir.exists():
                figures = list(fig_dir.glob("*.png"))
                csvs = list(fig_dir.glob("*.csv"))
                
                logger.success(f"✓ Generated {len(figures)} figures in {fig_dir}/")
                logger.success(f"✓ Generated {len(csvs)} metric CSVs in {fig_dir}/")
                
                for csv in sorted(csvs):
                    logger.info(f"  - {csv.name}")
            
        except Exception as e:
            logger.error(f"✗ MODELS phase failed: {e}")
            raise
        
        logger.info("=" * 80)
        logger.success("✓ MODELS phase complete")
        logger.info("=" * 80)
    
    def run_phase_evaluation(self) -> None:
        """
        EVALUATION phase: Evaluate clustering and supervised models.
        """
        logger.info("=" * 80)
        logger.info("PHASE: EVALUATION (Model & Cluster Evaluation)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would execute:")
            logger.info("  - Module: src.evaluation.evaluate_segmentation.evaluate_segmentation()")
            logger.info("  - Module: src.evaluation.evaluate_models.evaluate_models()")
            logger.info("  - Figures: reports/figures/5_clusters/, reports/figures/6_models/")
            return
        
        try:
            # Evaluate segmentation
            logger.info("Evaluating segmentation quality...")
            seg_metrics = evaluate_segmentation.evaluate_segmentation(self.config)
            
            logger.info("")
            logger.info("Segmentation Quality Metrics:")
            logger.info(f"  - Silhouette Score: {seg_metrics.get('silhouette_score', 'N/A'):.4f}")
            logger.info(f"  - Davies-Bouldin Index: {seg_metrics.get('davies_bouldin_index', 'N/A'):.4f}")
            logger.info(f"  - Calinski-Harabasz Index: {seg_metrics.get('calinski_harabasz_index', 'N/A'):.2f}")
            
            # Evaluate models
            logger.info("")
            logger.info("Evaluating supervised models...")
            model_metrics = evaluate_models.evaluate_models(self.config)
            
            logger.info("")
            logger.success(f"✓ Evaluated {len(model_metrics)} target(s)")
            
            # List generated figures
            for fig_dir_name in ["5_clusters", "6_models"]:
                fig_dir = Path(f"reports/figures/{fig_dir_name}")
                if fig_dir.exists():
                    eval_figures = [f for f in fig_dir.glob("*.png") if "silhouette" in f.name or "confusion" in f.name or "roc_pr" in f.name or "lift_gain" in f.name]
                    if eval_figures:
                        logger.info(f"✓ Evaluation figures in {fig_dir}/:")
                        for fig in sorted(eval_figures)[:3]:
                            logger.info(f"  - {fig.name}")
            
        except Exception as e:
            logger.error(f"✗ EVALUATION phase failed: {e}")
            raise
        
        logger.info("=" * 80)
        logger.success("✓ EVALUATION phase complete")
        logger.info("=" * 80)
    
    def run_phase_analytics(self) -> None:
        """
        ANALYTICS phase: Build analytics layer (MVs and views).
        """
        logger.info("=" * 80)
        logger.info("PHASE: ANALYTICS (Analytics Layer)")
        logger.info("=" * 80)
        
        if self.dry_run:
            logger.info("[DRY RUN] Would execute:")
            logger.info("  - Module: src.analytics.build_analytics_views.main()")
            logger.info("  - MVs: analytics.user_behavior_daily_mv, analytics.usage_by_dimension_mv")
            logger.info("  - Views: analytics.cluster_summary, analytics.cluster_actions")
            logger.info("  - SQL Templates: sql/analytics/*.sql.j2")
            return
        
        try:
            build_analytics_views_main()
            
            # Verify outputs
            logger.info("")
            logger.info("Verifying analytics objects...")
            
            objects = [
                "analytics.user_behavior_daily_mv",
                "analytics.usage_by_dimension_mv",
                "analytics.cluster_summary",
                "analytics.cluster_actions"
            ]
            
            for obj in objects:
                try:
                    count = fetch_df(f"SELECT COUNT(*) as cnt FROM {obj}", self.engine).iloc[0]['cnt']
                    logger.success(f"✓ {obj}: {count:,} rows")
                except Exception as e:
                    logger.warning(f"⚠ {obj}: Could not verify ({e})")
            
        except Exception as e:
            logger.error(f"✗ ANALYTICS phase failed: {e}")
            raise
        
        logger.info("=" * 80)
        logger.success("✓ ANALYTICS phase complete")
        logger.info("=" * 80)
    
    def run_phase_kpis(self) -> None:
        """
        KPIs phase: Log paths to KPI notebooks (do not execute).
        """
        logger.info("=" * 80)
        logger.info("PHASE: KPIs (Key Performance Indicators)")
        logger.info("=" * 80)
        
        logger.info("This phase does not execute notebooks. Notebooks are run manually.")
        logger.info("")
        logger.info("📊 KPI NOTEBOOKS:")
        logger.info("=" * 80)
        logger.info("")
        logger.info("1. Master Deliverable:")
        logger.info("   ./Caso_Head_of_Data_TODO_Notebook.ipynb")
        logger.info("")
        logger.info("2. KPIs and Insights Analysis:")
        logger.info("   notebook/analytics/7.0.0_kpis_and_insights.ipynb")
        logger.info("")
        logger.info("=" * 80)
        logger.info("")
        logger.info("To open in Jupyter:")
        logger.info("  $ jupyter notebook")
        logger.info("")
        logger.info("Or to run in JupyterLab:")
        logger.info("  $ jupyter lab")
        logger.info("")
        
        # Check if notebooks exist
        notebooks = [
            Path("Caso_Head_of_Data_TODO_Notebook.ipynb"),
            Path("notebook/analytics/7.0.0_kpis_and_insights.ipynb")
        ]
        
        logger.info("Notebook status:")
        for nb in notebooks:
            if nb.exists():
                logger.success(f"✓ Found: {nb}")
            else:
                logger.warning(f"⚠ Not found: {nb}")
        
        logger.info("=" * 80)
        logger.success("✓ KPIs phase complete")
        logger.info("=" * 80)
    
    def run_phase(self, phase: str) -> None:
        """
        Execute a single phase.
        
        Args:
            phase: Phase name to execute
        """
        phase_start = time.time()
        
        phase_methods = {
            "infra": self.run_phase_infra,
            "raw": self.run_phase_raw,
            "stg": self.run_phase_stg,
            "interim": self.run_phase_interim,
            "features": self.run_phase_features,
            "processed": self.run_phase_processed,
            "segmentation": self.run_phase_segmentation,
            "models": self.run_phase_models,
            "evaluation": self.run_phase_evaluation,
            "analytics": self.run_phase_analytics,
            "kpis": self.run_phase_kpis
        }
        
        if phase not in phase_methods:
            logger.error(f"Unknown phase: {phase}")
            raise ValueError(f"Unknown phase: {phase}")
        
        logger.info("")
        logger.info(f"▶ Starting phase: {phase.upper()}")
        logger.info("")
        
        try:
            phase_methods[phase]()
            phase_elapsed = time.time() - phase_start
            self.phase_timings[phase] = phase_elapsed
            
            logger.info("")
            logger.success(f"✓ Phase {phase.upper()} completed in {phase_elapsed:.2f}s")
            logger.info("")
            
        except Exception as e:
            phase_elapsed = time.time() - phase_start
            self.phase_timings[phase] = phase_elapsed
            logger.error(f"✗ Phase {phase.upper()} failed after {phase_elapsed:.2f}s: {e}")
            raise
    
    def run_pipeline(self, phases: List[str]) -> None:
        """
        Execute pipeline for selected phases.
        
        Args:
            phases: List of phase names to execute in order
        """
        total_start = time.time()
        
        logger.info("=" * 80)
        logger.info("PIPELINE EXECUTION START")
        logger.info("=" * 80)
        logger.info(f"Phases to execute: {', '.join(phases)}")
        logger.info(f"Total phases: {len(phases)}")
        logger.info(f"Dry run: {self.dry_run}")
        logger.info("=" * 80)
        
        failed_phases = []
        
        for i, phase in enumerate(phases, 1):
            logger.info("")
            logger.info("=" * 80)
            logger.info(f"PHASE {i}/{len(phases)}: {phase.upper()}")
            logger.info("=" * 80)
            
            try:
                self.run_phase(phase)
            except Exception as e:
                failed_phases.append(phase)
                logger.error(f"Phase {phase} failed, aborting pipeline")
                break
        
        total_elapsed = time.time() - total_start
        
        # Summary
        logger.info("")
        logger.info("=" * 80)
        logger.info("PIPELINE EXECUTION SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Total time: {total_elapsed:.2f}s ({total_elapsed/60:.1f} minutes)")
        logger.info("")
        
        if self.phase_timings:
            logger.info("Phase timings:")
            for phase, elapsed in self.phase_timings.items():
                status = "✓" if phase not in failed_phases else "✗"
                logger.info(f"  {status} {phase:15s}: {elapsed:8.2f}s")
        
        logger.info("")
        
        if failed_phases:
            logger.error(f"✗ Pipeline FAILED at phase: {failed_phases[0]}")
            logger.info("=" * 80)
            sys.exit(1)
        else:
            logger.success("✓ Pipeline completed successfully!")
            logger.info("=" * 80)


def resolve_phases(
    only: Optional[str],
    from_phase: Optional[str],
    to_phase: Optional[str],
    skip: Optional[str]
) -> List[str]:
    """
    Resolve which phases to run based on CLI arguments.
    
    Args:
        only: Single phase or 'all'
        from_phase: Start phase for range
        to_phase: End phase for range
        skip: Comma-separated phases to skip
    
    Returns:
        List of phase names to execute
    """
    # Parse skip list
    skip_set: Set[str] = set()
    if skip:
        skip_set = {s.strip() for s in skip.split(",") if s.strip()}
        # Validate skip phases
        invalid_skip = skip_set - set(PHASE_ORDER)
        if invalid_skip:
            raise ValueError(f"Invalid phases in --skip: {', '.join(invalid_skip)}")
    
    # Determine phases
    if only:
        if only == "all":
            # All phases except those in skip
            phases = [p for p in PHASE_ORDER if p not in skip_set]
        else:
            # Single phase
            if only not in PHASE_ORDER:
                raise ValueError(f"Invalid phase: {only}")
            if only in skip_set:
                logger.warning(f"Phase '{only}' is in skip list, nothing to run")
                phases = []
            else:
                phases = [only]
    else:
        # Range from from_phase to to_phase
        start_phase = from_phase if from_phase else PHASE_ORDER[0]
        end_phase = to_phase if to_phase else PHASE_ORDER[-1]
        
        if start_phase not in PHASE_ORDER:
            raise ValueError(f"Invalid --from-phase: {start_phase}")
        if end_phase not in PHASE_ORDER:
            raise ValueError(f"Invalid --to-phase: {end_phase}")
        
        start_idx = PHASE_ORDER.index(start_phase)
        end_idx = PHASE_ORDER.index(end_phase)
        
        if start_idx > end_idx:
            raise ValueError(f"Invalid range: {start_phase} comes after {end_phase}")
        
        # Extract range and apply skip
        phases = [p for p in PHASE_ORDER[start_idx:end_idx+1] if p not in skip_set]
    
    return phases


def main():
    """Main entry point for the orchestrator."""
    parser = argparse.ArgumentParser(
        description="Orchestrate the Postgres-first analytics pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all phases
  python -m src.main --only all
  
  # Run specific phase
  python -m src.main --only raw
  
  # Run phase range
  python -m src.main --from-phase interim --to-phase analytics
  
  # Run all except some phases
  python -m src.main --only all --skip models,evaluation
  
  # Dry run to see execution plan
  python -m src.main --only all --dry-run
  
  # Debug mode
  python -m src.main --only raw --log-level DEBUG
        """
    )
    
    # Phase selection
    parser.add_argument(
        "--only",
        choices=PHASE_ORDER + ["all"],
        help="Run only this phase (or 'all' for full pipeline)"
    )
    parser.add_argument(
        "--from-phase",
        choices=PHASE_ORDER,
        help="First phase in range to run (inclusive)"
    )
    parser.add_argument(
        "--to-phase",
        choices=PHASE_ORDER,
        help="Last phase in range to run (inclusive)"
    )
    parser.add_argument(
        "--skip",
        help="Comma-separated list of phases to skip"
    )
    
    # Execution options
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show execution plan without running"
    )
    parser.add_argument(
        "--concurrently",
        action="store_true",
        help="(Ignored - modules handle concurrent refresh automatically)"
    )
    parser.add_argument(
        "--force-recreate",
        action="store_true",
        help="(Ignored - modules already use DROP/CREATE pattern)"
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)"
    )
    
    args = parser.parse_args()
    
    # Validate argument combinations
    if args.only and (args.from_phase or args.to_phase):
        parser.error("Cannot use --only with --from-phase/--to-phase")
    
    if not args.only and not args.from_phase and not args.to_phase:
        parser.error("Must specify --only, or --from-phase/--to-phase")
    
    # Note: --concurrently and --force-recreate are accepted but ignored
    if args.concurrently:
        logger.info("Note: --concurrently flag is ignored (modules handle concurrent refresh automatically)")
    if args.force_recreate:
        logger.info("Note: --force-recreate flag is ignored (modules already use DROP/CREATE pattern)")
    
    try:
        # Resolve phases to execute
        phases = resolve_phases(args.only, args.from_phase, args.to_phase, args.skip)
        
        if not phases:
            logger.error("No phases to execute (empty after applying skip list)")
            sys.exit(1)
        
        # Create orchestrator
        orchestrator = PipelineOrchestrator(
            dry_run=args.dry_run,
            log_level=args.log_level
        )
        
        # Validate environment (skip DB connection in dry-run)
        if not orchestrator.validate_environment():
            logger.error("Environment validation failed")
            sys.exit(1)
        
        # Run pipeline
        orchestrator.run_pipeline(phases)
        
    except KeyboardInterrupt:
        logger.warning("\n\nPipeline interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"\n\nPipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()


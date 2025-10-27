"""
src/modeling/create_synthetic_targets.py

Purpose: Create synthetic target variables for supervised learning.
This is for demonstration purposes in the case study.

In production, these would be derived from:
- churned_30d: Users inactive for 30+ days after observation window
- will_purchase: Users who made a purchase after observation window

Usage:
    python -m src.modeling.create_synthetic_targets
    OR
    python src/modeling/create_synthetic_targets.py
"""
import sys
from pathlib import Path

# Add project root to path for direct script execution
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import yaml
from loguru import logger

from src.db.run_sql import fetch_df, execute_sql
from src.db.engine import get_engine


def load_config() -> dict:
    """Load configuration from config.yaml."""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def create_synthetic_targets(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """
    Create synthetic target variables based on behavioral features.
    
    In a real scenario, these would be:
    - churned_30d: Binary indicator if user became inactive 30 days after observation
    - will_purchase: Binary indicator if user made a purchase after observation
    
    For this demo, we create synthetic targets with realistic patterns:
    - Churn is more likely for users with low engagement
    - Purchase is more likely for premium users and high engagement
    
    Args:
        df: Features DataFrame
        random_state: Random seed for reproducibility
    
    Returns:
        DataFrame with added target columns
    """
    np.random.seed(random_state)
    df = df.copy()
    
    # Normalize engagement metrics for scoring (0-1 scale)
    df['engagement_score'] = 0.0
    
    if 'sessions_30d' in df.columns:
        sessions_norm = df['sessions_30d'] / (df['sessions_30d'].quantile(0.95) + 1)
        df['engagement_score'] += sessions_norm.clip(0, 1) * 0.4
    
    if 'play_30d' in df.columns:
        plays_norm = df['play_30d'] / (df['play_30d'].quantile(0.95) + 1)
        df['engagement_score'] += plays_norm.clip(0, 1) * 0.3
    
    if 'unique_active_days_30d' in df.columns:
        days_norm = df['unique_active_days_30d'] / 30.0
        df['engagement_score'] += days_norm.clip(0, 1) * 0.3
    
    # Clip to 0-1 range
    df['engagement_score'] = df['engagement_score'].clip(0, 1)
    
    # Create churned_30d target
    # Lower engagement = higher churn probability
    base_churn_prob = 0.25  # 25% baseline churn rate
    churn_prob = base_churn_prob + (1 - df['engagement_score']) * 0.4
    
    # Add some randomness
    df['churned_30d'] = (np.random.random(len(df)) < churn_prob).astype(int)
    
    # Create will_purchase target
    # Higher engagement + premium subscription = higher purchase probability
    base_purchase_prob = 0.15  # 15% baseline purchase rate
    purchase_prob = base_purchase_prob + df['engagement_score'] * 0.3
    
    # Premium users more likely to purchase
    if 'subscription_type' in df.columns:
        is_premium = df['subscription_type'] == 'premium'
        purchase_prob = np.where(is_premium, purchase_prob * 1.5, purchase_prob)
    
    # Clip probabilities
    purchase_prob = np.clip(purchase_prob, 0, 0.8)
    
    # Add some randomness
    df['will_purchase'] = (np.random.random(len(df)) < purchase_prob).astype(int)
    
    # Drop temporary column
    df = df.drop(columns=['engagement_score'])
    
    return df


def main():
    """Main execution function."""
    logger.info("=" * 80)
    logger.info("Creating Synthetic Target Variables")
    logger.info("=" * 80)
    logger.warning("Note: This creates synthetic targets for demonstration purposes.")
    logger.warning("In production, targets should be derived from actual outcomes.")
    logger.info("=" * 80)
    
    # Load configuration
    config = load_config()
    random_state = config["preprocessing"]["random_state"]
    
    # Get database engine
    engine = get_engine()
    
    # Load features
    logger.info("Loading features from features.user_features...")
    df = fetch_df("SELECT * FROM features.user_features;", engine=engine)
    logger.info(f"Loaded {len(df)} rows")
    
    # Create synthetic targets
    logger.info("Creating synthetic target variables...")
    df_with_targets = create_synthetic_targets(df, random_state=random_state)
    
    # Log target statistics
    logger.info("\nTarget Statistics:")
    logger.info(f"  churned_30d: {df_with_targets['churned_30d'].mean():.2%} positive rate")
    logger.info(f"  will_purchase: {df_with_targets['will_purchase'].mean():.2%} positive rate")
    
    # Save back to database by updating the features table
    logger.info("\nUpdating features.user_features with target columns...")
    
    # Add columns if they don't exist
    try:
        execute_sql("""
            ALTER TABLE features.user_features 
            ADD COLUMN IF NOT EXISTS churned_30d INTEGER;
        """, engine=engine)
        
        execute_sql("""
            ALTER TABLE features.user_features 
            ADD COLUMN IF NOT EXISTS will_purchase INTEGER;
        """, engine=engine)
        
        logger.info("Target columns added to features.user_features")
    except Exception as e:
        logger.warning(f"Could not add columns (may already exist): {e}")
    
    # Update the values
    logger.info("Updating target values...")
    for _, row in df_with_targets.iterrows():
        update_sql = f"""
            UPDATE features.user_features
            SET churned_30d = {row['churned_30d']},
                will_purchase = {row['will_purchase']}
            WHERE user_id = '{row['user_id']}';
        """
        execute_sql(update_sql, engine=engine)
    
    logger.success("✓ Target variables created and saved to database")
    logger.info("=" * 80)
    logger.info("Next step: Rebuild processed.churn_purchase_dataset to include targets")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()


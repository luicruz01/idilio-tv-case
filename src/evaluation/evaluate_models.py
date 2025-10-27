"""
src/evaluation/evaluate_models.py

Purpose: Centralized evaluation for supervised tasks (churn/purchase).
Compute ROC/PR/CM, lift/gain curves, and save plots & CSV summaries.
Optionally persist target rate summaries to analytics.targets_summary.

DB-first approach: reads from processed.churn_purchase_dataset.
Outputs: reports/figures/6_models/
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
from sklearn.metrics import (
    roc_auc_score, 
    average_precision_score, 
    precision_recall_curve, 
    roc_curve, 
    f1_score, 
    confusion_matrix,
    classification_report
)
from datetime import datetime

# Import DB utilities
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from db.engine import get_engine
from db.run_sql import fetch_df, execute_sql


def load_config(path: Path = Path("src/config.yaml")) -> dict:
    """Load YAML configuration from disk."""
    logger.info(f"Loading configuration from {path}")
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    
    logger.info("Configuration loaded successfully")
    return cfg


def load_supervised_data(cfg: dict) -> pd.DataFrame:
    """
    Load supervised dataset from database.
    
    Args:
        cfg: Configuration dictionary
        
    Returns:
        DataFrame with features and targets
        
    Raises:
        Exception if table is not present
    """
    logger.info("Loading supervised dataset from processed.churn_purchase_dataset")
    try:
        df = fetch_df("SELECT * FROM processed.churn_purchase_dataset;")
        logger.info(f"Loaded {len(df)} rows from churn_purchase_dataset")
        logger.info(f"Columns: {df.columns.tolist()}")
        return df
    except Exception as e:
        logger.error(f"Failed to load churn_purchase_dataset: {e}")
        raise


def compute_baseline_metrics(y: np.ndarray, target_name: str) -> Dict:
    """
    Compute baseline statistics for a target variable.
    
    Args:
        y: Binary target array (0/1)
        target_name: Name of the target
        
    Returns:
        Dictionary of baseline metrics
    """
    positive_rate = y.mean()
    n_positive = y.sum()
    n_total = len(y)
    
    logger.info(f"{target_name} - Positive rate: {positive_rate:.4f} ({n_positive}/{n_total})")
    
    metrics = {
        "target": target_name,
        "n_total": n_total,
        "n_positive": int(n_positive),
        "n_negative": int(n_total - n_positive),
        "positive_rate": positive_rate,
        "baseline_accuracy": max(positive_rate, 1 - positive_rate)
    }
    
    return metrics


def plot_lift_gain_curve(
    y_true: np.ndarray,
    scores: np.ndarray,
    target_name: str,
    fig_dir: Path
) -> None:
    """
    Plot lift and gain curves.
    
    Args:
        y_true: True binary labels
        scores: Predicted scores (higher = more likely positive)
        target_name: Name of target variable
        fig_dir: Directory to save figure
    """
    logger.info(f"Creating lift/gain curves for {target_name}")
    
    # Sort by descending score
    sorted_indices = np.argsort(scores)[::-1]
    y_sorted = y_true[sorted_indices]
    
    # Compute cumulative metrics
    n_samples = len(y_true)
    n_positives = y_true.sum()
    
    cumulative_positives = np.cumsum(y_sorted)
    cumulative_samples = np.arange(1, n_samples + 1)
    
    # Gain curve: % of positives captured vs % of population
    pct_population = cumulative_samples / n_samples * 100
    pct_positives_captured = cumulative_positives / n_positives * 100
    
    # Lift curve: ratio of observed positive rate to baseline
    observed_rate = cumulative_positives / cumulative_samples
    baseline_rate = n_positives / n_samples
    lift = observed_rate / baseline_rate
    
    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Gain curve
    ax1.plot(pct_population, pct_positives_captured, label='Model', linewidth=2, color='blue')
    ax1.plot([0, 100], [0, 100], '--', label='Random', color='gray')
    ax1.fill_between(pct_population, pct_positives_captured, pct_population, alpha=0.2, color='blue')
    ax1.set_xlabel('% of Population', fontsize=12)
    ax1.set_ylabel('% of Positives Captured', fontsize=12)
    ax1.set_title(f'Gain Curve - {target_name}', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_xlim([0, 100])
    ax1.set_ylim([0, 100])
    
    # Lift curve
    ax2.plot(pct_population, lift, linewidth=2, color='green')
    ax2.axhline(y=1, linestyle='--', color='gray', label='Baseline (Lift=1)')
    ax2.fill_between(pct_population, lift, 1, where=(lift >= 1), alpha=0.2, color='green')
    ax2.set_xlabel('% of Population', fontsize=12)
    ax2.set_ylabel('Lift', fontsize=12)
    ax2.set_title(f'Lift Curve - {target_name}', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_xlim([0, 100])
    
    plt.tight_layout()
    out_path = fig_dir / f"lift_gain_{target_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved lift/gain curves to {out_path}")


def plot_roc_pr_curves(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    target_name: str,
    fig_dir: Path
) -> Dict:
    """
    Plot ROC and Precision-Recall curves.
    
    Args:
        y_true: True binary labels
        y_scores: Predicted probabilities
        target_name: Name of target variable
        fig_dir: Directory to save figure
        
    Returns:
        Dictionary with AUC metrics
    """
    logger.info(f"Creating ROC/PR curves for {target_name}")
    
    # Compute ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_scores)
    roc_auc = roc_auc_score(y_true, y_scores)
    
    # Compute PR curve
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_scores)
    pr_auc = average_precision_score(y_true, y_scores)
    
    logger.info(f"{target_name} - ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
    
    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # ROC curve
    ax1.plot(fpr, tpr, label=f'ROC (AUC={roc_auc:.3f})', linewidth=2, color='blue')
    ax1.plot([0, 1], [0, 1], '--', label='Random', color='gray')
    ax1.fill_between(fpr, tpr, alpha=0.2, color='blue')
    ax1.set_xlabel('False Positive Rate', fontsize=12)
    ax1.set_ylabel('True Positive Rate', fontsize=12)
    ax1.set_title(f'ROC Curve - {target_name}', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Precision-Recall curve
    ax2.plot(recall, precision, label=f'PR (AUC={pr_auc:.3f})', linewidth=2, color='green')
    baseline_precision = y_true.mean()
    ax2.axhline(y=baseline_precision, linestyle='--', label=f'Baseline ({baseline_precision:.3f})', color='gray')
    ax2.fill_between(recall, precision, baseline_precision, where=(precision >= baseline_precision), alpha=0.2, color='green')
    ax2.set_xlabel('Recall', fontsize=12)
    ax2.set_ylabel('Precision', fontsize=12)
    ax2.set_title(f'Precision-Recall Curve - {target_name}', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    out_path = fig_dir / f"roc_pr_{target_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved ROC/PR curves to {out_path}")
    
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc
    }


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_name: str,
    fig_dir: Path
) -> None:
    """
    Plot confusion matrix.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels
        target_name: Name of target variable
        fig_dir: Directory to save figure
    """
    logger.info(f"Creating confusion matrix for {target_name}")
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        cbar=True,
        square=True,
        xticklabels=['Negative', 'Positive'],
        yticklabels=['Negative', 'Positive'],
        ax=ax
    )
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'Confusion Matrix - {target_name}', fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    out_path = fig_dir / f"confusion_matrix_{target_name}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved confusion matrix to {out_path}")


def evaluate_target(
    df: pd.DataFrame,
    target_col: str,
    target_name: str,
    fig_dir: Path,
    score_col: Optional[str] = None
) -> Dict:
    """
    Evaluate a single target variable.
    
    Args:
        df: DataFrame with target and optional scores
        target_col: Name of target column
        target_name: Display name for target
        fig_dir: Directory to save figures
        score_col: Optional column with predicted scores/probabilities
        
    Returns:
        Dictionary of metrics
    """
    logger.info(f"Evaluating target: {target_name} (column: {target_col})")
    
    if target_col not in df.columns:
        logger.warning(f"Target column {target_col} not found - skipping")
        return {}
    
    y_true = df[target_col].values
    
    # Check if target is binary
    unique_values = np.unique(y_true)
    if not set(unique_values).issubset({0, 1}):
        logger.warning(f"Target {target_col} is not binary (values: {unique_values}) - skipping")
        return {}
    
    # Compute baseline metrics
    metrics = compute_baseline_metrics(y_true, target_name)
    
    # If we have scores, compute advanced metrics
    if score_col and score_col in df.columns:
        logger.info(f"Using scores from column: {score_col}")
        y_scores = df[score_col].values
        
        # ROC/PR curves
        auc_metrics = plot_roc_pr_curves(y_true, y_scores, target_name, fig_dir)
        metrics.update(auc_metrics)
        
        # Lift/Gain curves
        plot_lift_gain_curve(y_true, y_scores, target_name, fig_dir)
        
        # Confusion matrix at threshold 0.5
        y_pred = (y_scores >= 0.5).astype(int)
        plot_confusion_matrix(y_true, y_pred, target_name, fig_dir)
        
        # Compute F1 score
        f1 = f1_score(y_true, y_pred)
        metrics["f1_score_at_0.5"] = f1
        logger.info(f"{target_name} - F1 Score @ 0.5: {f1:.4f}")
        
    else:
        logger.info(f"No scores available for {target_name} - creating baseline visualizations only")
        
        # Create a simple bar plot showing class distribution
        fig, ax = plt.subplots(figsize=(8, 6))
        counts = pd.Series(y_true).value_counts().sort_index()
        colors = ['lightcoral', 'lightgreen']
        bars = ax.bar(['Negative (0)', 'Positive (1)'], counts.values, color=colors, edgecolor='black', alpha=0.7)
        
        # Add count labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}\n({height/len(y_true)*100:.1f}%)',
                    ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(f'Class Distribution - {target_name}', fontsize=13, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        out_path = fig_dir / f"class_distribution_{target_name}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved class distribution to {out_path}")
        
        logger.warning(f"Lift/gain and ROC/PR curves skipped for {target_name} (no prediction scores available)")
        logger.info(f"Note: To generate complete evaluation plots, provide prediction scores in the dataset")
    
    metrics["evaluated_at"] = datetime.now().isoformat()
    
    return metrics


def persist_targets_summary(all_metrics: List[Dict], engine) -> None:
    """
    Persist target summaries to analytics.targets_summary table.
    
    Args:
        all_metrics: List of metric dictionaries
        engine: SQLAlchemy engine
    """
    logger.info("Persisting target summaries to analytics.targets_summary")
    
    # Create analytics schema if not exists
    try:
        execute_sql("CREATE SCHEMA IF NOT EXISTS analytics;", engine)
    except Exception as e:
        logger.warning(f"Schema creation warning: {e}")
    
    # Convert to DataFrame
    df_summary = pd.DataFrame(all_metrics)
    
    if df_summary.empty:
        logger.warning("No metrics to persist")
        return
    
    # Write to database
    try:
        df_summary.to_sql(
            "targets_summary",
            con=engine,
            schema="analytics",
            if_exists="append",
            index=False
        )
        logger.info("Successfully persisted summaries to analytics.targets_summary")
    except Exception as e:
        logger.error(f"Failed to persist summaries: {e}")
        raise


def evaluate_models(cfg: Optional[dict] = None) -> List[Dict]:
    """
    Main function to evaluate supervised models.
    
    Args:
        cfg: Configuration dictionary (loads from file if not provided)
        
    Returns:
        List of metric dictionaries for each target
    """
    logger.info("=" * 80)
    logger.info("Starting model evaluation")
    logger.info("=" * 80)
    
    # Load configuration
    if cfg is None:
        cfg = load_config()
    
    # Get configuration parameters
    targets_cfg = cfg.get("targets", {})
    write_to_analytics = cfg.get("analytics", {}).get("targets_summary", False)
    
    # Setup output directory
    fig_dir = Path("reports/figures/6_models")
    fig_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {fig_dir}")
    
    # Load data
    df = load_supervised_data(cfg)
    
    if len(df) == 0:
        logger.error("Empty dataset - cannot evaluate")
        raise ValueError("Empty dataset")
    
    # Evaluate each target
    all_metrics = []
    
    for target_key, target_col in targets_cfg.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating target: {target_key}")
        logger.info(f"{'='*60}")
        
        # Check for associated score column (convention: {target}_pred or {target}_proba)
        score_col = None
        for potential_score_col in [f"{target_col}_pred", f"{target_col}_proba", f"{target_key}_pred", f"{target_key}_proba"]:
            if potential_score_col in df.columns:
                score_col = potential_score_col
                break
        
        metrics = evaluate_target(df, target_col, target_key, fig_dir, score_col)
        
        if metrics:
            all_metrics.append(metrics)
            
            # Save individual target metrics to CSV
            csv_path = fig_dir / f"metrics_{target_key}.csv"
            pd.DataFrame([metrics]).to_csv(csv_path, index=False)
            logger.info(f"Saved metrics to {csv_path}")
    
    # Check if any targets were evaluated
    if not all_metrics:
        logger.error("No targets were successfully evaluated")
        raise ValueError("No valid targets found in dataset")
    
    # Save combined metrics
    combined_csv = fig_dir / "metrics_all_targets.csv"
    pd.DataFrame(all_metrics).to_csv(combined_csv, index=False)
    logger.info(f"Saved combined metrics to {combined_csv}")
    
    # Optional: persist to database
    if write_to_analytics:
        engine = get_engine()
        persist_targets_summary(all_metrics, engine)
    else:
        logger.info("Skipping persistence to analytics.targets_summary (not enabled in config)")
    
    logger.info("=" * 80)
    logger.info("Model evaluation complete")
    logger.info("=" * 80)
    
    return all_metrics


if __name__ == "__main__":
    try:
        metrics = evaluate_models()
        logger.success("Evaluation completed successfully")
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


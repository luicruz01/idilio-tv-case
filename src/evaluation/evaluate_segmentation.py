"""
src/evaluation/evaluate_segmentation.py

Purpose: Compute cluster quality metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz)
and produce diagnostic plots. Optionally persist summary to analytics.cluster_quality.

DB-first approach: reads from processed.clustering_dataset and processed.cluster_labels.
Outputs: reports/figures/5_clusters/
"""

from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, silhouette_samples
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


def load_clustering_data(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load clustering dataset and cluster labels from database.
    
    Args:
        cfg: Configuration dictionary
        
    Returns:
        Tuple of (clustering_dataset, cluster_labels)
        
    Raises:
        Exception if required tables are not present
    """
    logger.info("Loading clustering dataset from processed.clustering_dataset")
    try:
        X_df = fetch_df("SELECT * FROM processed.clustering_dataset;")
        logger.info(f"Loaded {len(X_df)} rows from clustering_dataset")
    except Exception as e:
        logger.error(f"Failed to load clustering_dataset: {e}")
        raise
    
    logger.info("Loading cluster labels from processed.cluster_labels")
    try:
        labels_df = fetch_df("SELECT * FROM processed.cluster_labels;")
        logger.info(f"Loaded {len(labels_df)} rows from cluster_labels")
    except Exception as e:
        logger.error(f"Failed to load cluster_labels: {e}")
        raise
    
    if len(labels_df) == 0:
        logger.error("cluster_labels table is empty - run segmentation first")
        raise ValueError("cluster_labels table is empty")
    
    return X_df, labels_df


def compute_quality_metrics(X_numeric: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """
    Compute clustering quality metrics.
    
    Args:
        X_numeric: Feature matrix (n_samples, n_features)
        y: Cluster labels (n_samples,)
        
    Returns:
        Dictionary with silhouette, davies_bouldin, and calinski_harabasz scores
    """
    logger.info("Computing cluster quality metrics")
    
    n_clusters = len(np.unique(y))
    logger.info(f"Number of clusters: {n_clusters}")
    
    # Silhouette score (higher is better, range [-1, 1])
    silhouette = silhouette_score(X_numeric, y, metric="euclidean")
    logger.info(f"Silhouette Score: {silhouette:.4f}")
    
    # Davies-Bouldin Index (lower is better, minimum is 0)
    dbi = davies_bouldin_score(X_numeric, y)
    logger.info(f"Davies-Bouldin Index: {dbi:.4f}")
    
    # Calinski-Harabasz Index (higher is better)
    chi = calinski_harabasz_score(X_numeric, y)
    logger.info(f"Calinski-Harabasz Index: {chi:.2f}")
    
    metrics = {
        "silhouette_score": silhouette,
        "davies_bouldin_index": dbi,
        "calinski_harabasz_index": chi,
        "n_clusters": n_clusters,
        "n_samples": len(y),
        "computed_at": datetime.now().isoformat()
    }
    
    return metrics


def plot_silhouette_by_cluster(X_numeric: np.ndarray, y: np.ndarray, fig_dir: Path) -> None:
    """
    Create silhouette coefficient plot showing distribution per cluster.
    
    Args:
        X_numeric: Feature matrix
        y: Cluster labels
        fig_dir: Directory to save figure
    """
    logger.info("Creating silhouette plot by cluster")
    
    # Compute silhouette scores for all samples
    sample_silhouette_values = silhouette_samples(X_numeric, y, metric="euclidean")
    
    # Overall silhouette score
    silhouette_avg = np.mean(sample_silhouette_values)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7))
    
    y_lower = 10
    unique_labels = sorted(np.unique(y))
    
    for i, label in enumerate(unique_labels):
        # Aggregate silhouette scores for samples in this cluster
        ith_cluster_silhouette_values = sample_silhouette_values[y == label]
        ith_cluster_silhouette_values.sort()
        
        size_cluster_i = ith_cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i
        
        color = plt.cm.nipy_spectral(float(i) / len(unique_labels))
        ax.fill_betweenx(
            np.arange(y_lower, y_upper),
            0,
            ith_cluster_silhouette_values,
            facecolor=color,
            edgecolor=color,
            alpha=0.7,
        )
        
        # Label the cluster with its number at the middle
        ax.text(-0.05, y_lower + 0.5 * size_cluster_i, f"Cluster {label}")
        
        y_lower = y_upper + 10
    
    ax.set_title(f"Silhouette Plot (avg={silhouette_avg:.3f})")
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_ylabel("Cluster")
    ax.axvline(x=silhouette_avg, color="red", linestyle="--", label=f"Average: {silhouette_avg:.3f}")
    ax.legend()
    ax.set_ylim([0, y_lower])
    ax.set_xlim([-0.2, 1])
    
    plt.tight_layout()
    out_path = fig_dir / "silhouette_scores.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved silhouette plot to {out_path}")


def plot_cluster_sizes(y: np.ndarray, fig_dir: Path) -> None:
    """
    Create bar plot showing cluster sizes.
    
    Args:
        y: Cluster labels
        fig_dir: Directory to save figure
    """
    logger.info("Creating cluster sizes plot")
    
    unique, counts = np.unique(y, return_counts=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique)))
    
    bars = ax.bar(unique, counts, color=colors, edgecolor="black", alpha=0.8)
    
    # Add count labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f'{int(height)}',
            ha='center',
            va='bottom',
            fontweight='bold'
        )
    
    ax.set_xlabel("Cluster", fontsize=12)
    ax.set_ylabel("Number of Users", fontsize=12)
    ax.set_title("Cluster Sizes", fontsize=14, fontweight='bold')
    ax.set_xticks(unique)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    out_path = fig_dir / "cluster_sizes.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved cluster sizes plot to {out_path}")


def plot_pairplot_subset(X_df: pd.DataFrame, y: np.ndarray, id_col: str, fig_dir: Path, max_features: int = 4) -> None:
    """
    Create pairplot for a subset of features (to avoid heavy plots).
    
    Args:
        X_df: Full feature DataFrame
        y: Cluster labels
        id_col: ID column name to exclude
        fig_dir: Directory to save figure
        max_features: Maximum number of features to include
    """
    logger.info(f"Creating pairplot for up to {max_features} features")
    
    # Get numeric columns (exclude ID)
    numeric_cols = [col for col in X_df.columns if col != id_col and X_df[col].dtype in [np.float64, np.int64]]
    
    if len(numeric_cols) == 0:
        logger.warning("No numeric features found for pairplot")
        return
    
    # Select subset of features (prefer high-variance ones)
    if len(numeric_cols) > max_features:
        variances = X_df[numeric_cols].var().sort_values(ascending=False)
        selected_cols = variances.head(max_features).index.tolist()
        logger.info(f"Selected features for pairplot: {selected_cols}")
    else:
        selected_cols = numeric_cols
    
    # Create DataFrame with selected features and cluster labels
    plot_df = X_df[selected_cols].copy()
    plot_df['cluster'] = y
    
    # Subsample if too many rows (for performance)
    if len(plot_df) > 5000:
        logger.info(f"Subsampling {len(plot_df)} rows to 5000 for pairplot")
        plot_df = plot_df.sample(n=5000, random_state=42)
    
    # Create pairplot
    try:
        g = sns.pairplot(
            plot_df,
            hue='cluster',
            diag_kind='kde',
            plot_kws={'alpha': 0.6, 's': 20},
            palette='Set2'
        )
        g.fig.suptitle("Feature Pairplot by Cluster (subset)", y=1.01)
        
        out_path = fig_dir / "pairplot_subset.png"
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved pairplot to {out_path}")
    except Exception as e:
        logger.warning(f"Failed to create pairplot: {e}")


def persist_metrics_to_db(metrics: Dict, engine) -> None:
    """
    Persist cluster quality metrics to analytics.cluster_quality table.
    
    Args:
        metrics: Dictionary of metrics to persist
        engine: SQLAlchemy engine
    """
    logger.info("Persisting metrics to analytics.cluster_quality")
    
    # Create analytics schema if not exists
    try:
        execute_sql("CREATE SCHEMA IF NOT EXISTS analytics;", engine)
    except Exception as e:
        logger.warning(f"Schema creation warning: {e}")
    
    # Convert metrics to DataFrame
    df_metrics = pd.DataFrame([metrics])
    
    # Write to database
    try:
        df_metrics.to_sql(
            "cluster_quality",
            con=engine,
            schema="analytics",
            if_exists="append",
            index=False
        )
        logger.info("Successfully persisted metrics to analytics.cluster_quality")
    except Exception as e:
        logger.error(f"Failed to persist metrics: {e}")
        raise


def evaluate_segmentation(cfg: Optional[dict] = None) -> Dict[str, float]:
    """
    Main function to evaluate clustering results.
    
    Args:
        cfg: Configuration dictionary (loads from file if not provided)
        
    Returns:
        Dictionary of quality metrics
    """
    logger.info("=" * 80)
    logger.info("Starting segmentation evaluation")
    logger.info("=" * 80)
    
    # Load configuration
    if cfg is None:
        cfg = load_config()
    
    # Get configuration parameters
    id_col = cfg.get("preprocessing", {}).get("id_column", "user_id")
    figures_format = cfg.get("reporting", {}).get("figures_format", "png")
    write_to_analytics = cfg.get("analytics", {}).get("cluster_quality", False)
    
    # Setup output directory
    fig_dir = Path("reports/figures/5_clusters")
    fig_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {fig_dir}")
    
    # Load data
    X_df, labels_df = load_clustering_data(cfg)
    
    # Merge datasets on ID column
    logger.info(f"Merging datasets on {id_col}")
    df_merged = X_df.merge(labels_df, on=id_col, how="inner")
    logger.info(f"Merged dataset shape: {df_merged.shape}")
    
    if len(df_merged) == 0:
        logger.error("No data after merge - check that ID columns match")
        raise ValueError("Empty dataset after merge")
    
    # Extract features and labels
    y = df_merged["cluster_label"].values
    numeric_cols = [col for col in X_df.columns if col != id_col and X_df[col].dtype in [np.float64, np.int64]]
    X_numeric = df_merged[numeric_cols].values
    
    logger.info(f"Feature matrix shape: {X_numeric.shape}")
    logger.info(f"Number of clusters: {len(np.unique(y))}")
    
    # Compute quality metrics
    metrics = compute_quality_metrics(X_numeric, y)
    
    # Create plots
    plot_silhouette_by_cluster(X_numeric, y, fig_dir)
    plot_cluster_sizes(y, fig_dir)
    plot_pairplot_subset(X_df, y, id_col, fig_dir)
    
    # Optional: persist to database
    if write_to_analytics:
        engine = get_engine()
        persist_metrics_to_db(metrics, engine)
    else:
        logger.info("Skipping persistence to analytics.cluster_quality (not enabled in config)")
    
    logger.info("=" * 80)
    logger.info("Segmentation evaluation complete")
    logger.info("=" * 80)
    
    return metrics


if __name__ == "__main__":
    try:
        metrics = evaluate_segmentation()
        logger.success("Evaluation completed successfully")
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        sys.exit(1)


"""
src/segmentation/segment_users.py

Purpose: Train the clustering model (KMeans/GMM/DBSCAN), choose k when applicable,
write labels & profiles to Postgres, and save diagnostic figures.

DB-first approach: reads from processed.clustering_dataset, writes to 
processed.cluster_labels and processed.cluster_profiles.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from loguru import logger
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Optional UMAP support
try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    logger.warning("umap-learn not installed; UMAP visualization will be skipped if requested")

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


def ensure_dir(path: Path) -> None:
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)


def resolve_random_state(cfg: dict, key_path: str) -> int:
    """
    Resolve random_state_from reference like 'preprocessing.random_state'.
    If key_path is an int, return it directly.
    """
    if isinstance(key_path, int):
        return key_path
    
    parts = key_path.split(".")
    val = cfg
    for part in parts:
        val = val.get(part)
        if val is None:
            raise ValueError(f"Cannot resolve random_state path: {key_path}")
    
    if not isinstance(val, int):
        raise ValueError(f"Random state at {key_path} is not an int: {val}")
    
    return val


def maybe_subsample(
    X: np.ndarray, sample_size: Optional[int], random_state: int
) -> np.ndarray:
    """
    If sample_size is set and smaller than X, subsample without replacement.
    Otherwise return X as-is.
    """
    if sample_size is None or sample_size >= X.shape[0]:
        return X
    
    rng = np.random.default_rng(random_state)
    indices = rng.choice(X.shape[0], size=sample_size, replace=False)
    logger.debug(f"Subsampling {sample_size:,} / {X.shape[0]:,} rows for k-selection")
    return X[indices]


def select_k_kmeans(
    X: np.ndarray,
    k_range: List[int],
    criterion: str,
    sample_size: Optional[int],
    random_state: int,
    silhouette_metric: str,
) -> Tuple[int, Dict]:
    """
    Select best k for KMeans using silhouette or elbow (inertia).
    Returns (best_k, diagnostics).
    """
    logger.info(f"Selecting k for KMeans using {criterion} criterion on range {k_range}")
    X_sample = maybe_subsample(X, sample_size, random_state)

    diagnostics = {"k_range": k_range}

    if criterion == "silhouette":
        scores = []
        for k in k_range:
            if k > X_sample.shape[0]:
                logger.warning(f"k={k} > sample size; skipping")
                scores.append(-1)
                continue
            
            model = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
            labels = model.fit_predict(X_sample)
            
            if len(np.unique(labels)) < 2:
                logger.warning(f"k={k} resulted in <2 clusters; silhouette undefined")
                scores.append(-1)
            else:
                try:
                    score = silhouette_score(X_sample, labels, metric=silhouette_metric)
                    scores.append(score)
                    logger.debug(f"k={k} → silhouette={score:.4f}")
                except Exception as e:
                    logger.warning(f"k={k} silhouette computation failed: {e}")
                    scores.append(-1)
        
        diagnostics["silhouette_scores"] = scores
        
        if all(s <= -1 for s in scores):
            logger.warning("All silhouette scores failed; falling back to k=3 as default.")
            best_k = 3 if 3 in k_range else k_range[0]
        else:
            best_k = k_range[np.argmax(scores)]
        
        logger.info(f"Best k by silhouette: {best_k} (score={max(scores):.4f})")

    elif criterion == "elbow":
        inertias = []
        for k in k_range:
            if k > X_sample.shape[0]:
                logger.warning(f"k={k} > sample size; skipping")
                inertias.append(np.inf)
                continue
            
            model = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
            model.fit(X_sample)
            inertias.append(model.inertia_)
            logger.debug(f"k={k} → inertia={model.inertia_:.2f}")
        
        diagnostics["inertias"] = inertias
        
        # Simple elbow heuristic: pick largest relative drop
        if len(inertias) < 2:
            best_k = k_range[0]
        else:
            drops = [
                (inertias[i] - inertias[i + 1]) / (inertias[i] + 1e-12)
                for i in range(len(inertias) - 1)
            ]
            best_idx = np.argmax(drops)
            best_k = k_range[best_idx]
        
        logger.info(f"Best k by elbow heuristic: {best_k}")
    
    else:
        raise ValueError(f"Unknown criterion: {criterion}")

    return best_k, diagnostics


def select_k_gmm(
    X: np.ndarray,
    k_range: List[int],
    criterion: str,
    sample_size: Optional[int],
    random_state: int,
    silhouette_metric: str,
    gmm_params: dict,
) -> Tuple[int, Dict]:
    """
    Select best k for GMM using silhouette on argmax labels.
    Returns (best_k, diagnostics).
    """
    logger.info(f"Selecting k for GMM using {criterion} criterion on range {k_range}")
    X_sample = maybe_subsample(X, sample_size, random_state)

    diagnostics = {"k_range": k_range}

    if criterion == "silhouette":
        scores = []
        for k in k_range:
            if k > X_sample.shape[0]:
                logger.warning(f"k={k} > sample size; skipping")
                scores.append(-1)
                continue
            
            model = GaussianMixture(
                n_components=k,
                covariance_type=gmm_params.get("covariance_type", "full"),
                reg_covar=gmm_params.get("reg_covar", 1e-6),
                max_iter=gmm_params.get("max_iter", 100),
                tol=gmm_params.get("tol", 1e-3),
                n_init=gmm_params.get("n_init", 1),
                random_state=random_state,
            )
            model.fit(X_sample)
            labels = model.predict(X_sample)
            
            if len(np.unique(labels)) < 2:
                logger.warning(f"k={k} resulted in <2 clusters; silhouette undefined")
                scores.append(-1)
            else:
                try:
                    score = silhouette_score(X_sample, labels, metric=silhouette_metric)
                    scores.append(score)
                    logger.debug(f"k={k} → silhouette={score:.4f}")
                except Exception as e:
                    logger.warning(f"k={k} silhouette computation failed: {e}")
                    scores.append(-1)
        
        diagnostics["silhouette_scores"] = scores
        
        if all(s <= -1 for s in scores):
            logger.warning("All silhouette scores failed; falling back to k=3 as default.")
            best_k = 3 if 3 in k_range else k_range[0]
        else:
            best_k = k_range[np.argmax(scores)]
        
        logger.info(f"Best k by silhouette: {best_k} (score={max(scores):.4f})")
    
    elif criterion == "elbow":
        # For GMM, use BIC (lower is better)
        bics = []
        for k in k_range:
            if k > X_sample.shape[0]:
                logger.warning(f"k={k} > sample size; skipping")
                bics.append(np.inf)
                continue
            
            model = GaussianMixture(
                n_components=k,
                covariance_type=gmm_params.get("covariance_type", "full"),
                reg_covar=gmm_params.get("reg_covar", 1e-6),
                max_iter=gmm_params.get("max_iter", 100),
                tol=gmm_params.get("tol", 1e-3),
                n_init=gmm_params.get("n_init", 1),
                random_state=random_state,
            )
            model.fit(X_sample)
            bic = model.bic(X_sample)
            bics.append(bic)
            logger.debug(f"k={k} → BIC={bic:.2f}")
        
        diagnostics["bics"] = bics
        best_k = k_range[np.argmin(bics)]
        logger.info(f"Best k by BIC: {best_k} (BIC={min(bics):.2f})")
    
    else:
        raise ValueError(f"Unknown criterion: {criterion}")

    return best_k, diagnostics


def fit_kmeans(X: np.ndarray, k: int, params: dict, random_state: int) -> KMeans:
    """Train KMeans with given parameters."""
    logger.info(f"Training KMeans with k={k}")
    model = KMeans(
        n_clusters=k,
        n_init=params.get("n_init", "auto"),
        max_iter=int(params.get("max_iter", 300)),
        tol=float(params.get("tol", 1e-4)),
        random_state=random_state,
    )
    model.fit(X)
    logger.info(f"KMeans converged: {model.n_iter_} iterations, inertia={model.inertia_:.2f}")
    return model


def fit_gmm(X: np.ndarray, k: int, params: dict, random_state: int) -> GaussianMixture:
    """Train Gaussian Mixture Model with given parameters."""
    logger.info(f"Training GMM with k={k}")
    model = GaussianMixture(
        n_components=k,
        covariance_type=params.get("covariance_type", "full"),
        reg_covar=float(params.get("reg_covar", 1e-6)),
        max_iter=int(params.get("max_iter", 100)),
        tol=float(params.get("tol", 1e-3)),
        n_init=int(params.get("n_init", 1)),
        random_state=random_state,
    )
    model.fit(X)
    converged = "yes" if model.converged_ else "NO"
    logger.info(f"GMM converged: {converged}, n_iter={model.n_iter_}, lower_bound={model.lower_bound_:.2f}")
    return model


def fit_dbscan(X: np.ndarray, params: dict) -> DBSCAN:
    """Train DBSCAN with given parameters."""
    logger.info("Training DBSCAN")
    model = DBSCAN(
        eps=float(params.get("eps", 0.5)),
        min_samples=int(params.get("min_samples", 5)),
        metric=params.get("metric", "euclidean"),
        leaf_size=int(params.get("leaf_size", 30)),
    )
    model.fit(X)
    n_clusters = len(set(model.labels_)) - (1 if -1 in model.labels_ else 0)
    n_noise = list(model.labels_).count(-1)
    logger.info(f"DBSCAN found {n_clusters} clusters + {n_noise} noise points")
    return model


def get_labels(estimator, X: np.ndarray, algorithm: str) -> np.ndarray:
    """
    Extract cluster labels from fitted estimator.
    For DBSCAN, labels_ includes -1 for noise.
    For KMeans/GMM, use predict().
    """
    if algorithm == "dbscan":
        return estimator.labels_
    elif algorithm in ("kmeans", "gmm"):
        return estimator.predict(X)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")


def build_profiles_long(
    feature_names: List[str], 
    X: np.ndarray, 
    labels: np.ndarray, 
    agg: str
) -> pd.DataFrame:
    """
    Compute per-cluster profiles in long form.
    Returns DataFrame with columns: cluster_label, feature, value
    """
    logger.info(f"Building cluster profiles using {agg} aggregation (long form)")
    
    df = pd.DataFrame(X, columns=feature_names)
    df["_cluster"] = labels
    
    rows = []
    unique_labels = sorted(df["_cluster"].unique())
    
    for label in unique_labels:
        cluster_df = df[df["_cluster"] == label].drop(columns=["_cluster"])
        
        if agg == "mean":
            agg_vals = cluster_df.mean()
        elif agg == "median":
            agg_vals = cluster_df.median()
        else:
            raise ValueError(f"Unknown aggregation: {agg}")
        
        for feature, value in agg_vals.items():
            rows.append({
                "cluster_label": label,
                "feature": feature,
                "value": value
            })
    
    profile_df = pd.DataFrame(rows)
    logger.info(f"Cluster profiles built: {len(profile_df)} rows (long form)")
    return profile_df


def plot_k_diagnostics(
    diagnostics: dict,
    criterion: str,
    algorithm: str,
    out_dir: Path,
    fmt: str,
) -> None:
    """Plot k-selection diagnostics (silhouette scores or elbow curve)."""
    k_range = diagnostics.get("k_range", [])
    
    if criterion == "silhouette" and "silhouette_scores" in diagnostics:
        scores = diagnostics["silhouette_scores"]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(k_range, scores, marker="o", linewidth=2, markersize=8)
        ax.set_xlabel("Number of Clusters (k)", fontsize=12)
        ax.set_ylabel("Silhouette Score", fontsize=12)
        ax.set_title(f"{algorithm.upper()} k-Selection: Silhouette Scores", fontsize=14)
        ax.grid(True, alpha=0.3)
        out_path = out_dir / f"silhouette_scores.{fmt}"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info(f"Saved silhouette diagnostic: {out_path}")
    
    elif criterion == "elbow":
        if "inertias" in diagnostics:
            inertias = diagnostics["inertias"]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(k_range, inertias, marker="o", linewidth=2, markersize=8)
            ax.set_xlabel("Number of Clusters (k)", fontsize=12)
            ax.set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=12)
            ax.set_title("KMeans k-Selection: Elbow Curve", fontsize=14)
            ax.grid(True, alpha=0.3)
            out_path = out_dir / f"elbow_curve.{fmt}"
            plt.tight_layout()
            plt.savefig(out_path, dpi=150)
            plt.close(fig)
            logger.info(f"Saved elbow diagnostic: {out_path}")
        
        elif "bics" in diagnostics:
            bics = diagnostics["bics"]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(k_range, bics, marker="o", linewidth=2, markersize=8)
            ax.set_xlabel("Number of Clusters (k)", fontsize=12)
            ax.set_ylabel("Bayesian Information Criterion (BIC)", fontsize=12)
            ax.set_title("GMM k-Selection: BIC Curve", fontsize=14)
            ax.grid(True, alpha=0.3)
            out_path = out_dir / f"elbow_curve.{fmt}"
            plt.tight_layout()
            plt.savefig(out_path, dpi=150)
            plt.close(fig)
            logger.info(f"Saved BIC diagnostic: {out_path}")


def plot_pca_2d(
    feature_names: List[str],
    X: np.ndarray,
    labels: np.ndarray,
    out_dir: Path,
    fmt: str,
    pca_cfg: dict
) -> None:
    """Project data to 2D via PCA and scatter plot colored by cluster labels."""
    logger.info("Generating PCA 2D scatter plot")
    
    pca = PCA(
        n_components=pca_cfg.get("pca_components", 2),
        whiten=pca_cfg.get("pca_whiten", False),
    )
    X_2d = pca.fit_transform(X)
    explained = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(10, 7))
    unique_labels = sorted(set(labels))
    
    for label in unique_labels:
        mask = labels == label
        label_str = "Noise" if label == -1 else f"Cluster {label}"
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            label=label_str,
            alpha=0.6,
            edgecolors="k",
            linewidth=0.3,
            s=50
        )
    
    ax.set_xlabel(f"PC1 ({explained[0]:.1%} var)", fontsize=12)
    ax.set_ylabel(f"PC2 ({explained[1]:.1%} var)", fontsize=12)
    ax.set_title("Cluster Segmentation: PCA Projection", fontsize=14)
    ax.legend(loc="best", frameon=True)
    ax.grid(True, alpha=0.3)

    out_path = out_dir / f"pca_scatter.{fmt}"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved PCA scatter: {out_path}")


def plot_umap_2d(
    feature_names: List[str],
    X: np.ndarray,
    labels: np.ndarray,
    out_dir: Path,
    fmt: str,
    umap_cfg: dict,
    random_state: int,
) -> None:
    """Project data to 2D via UMAP and scatter plot colored by cluster labels."""
    if not UMAP_AVAILABLE:
        logger.warning("UMAP not installed; skipping UMAP visualization.")
        return

    logger.info("Generating UMAP 2D scatter plot")
    
    reducer = umap.UMAP(
        n_neighbors=umap_cfg.get("n_neighbors", 15),
        min_dist=umap_cfg.get("min_dist", 0.1),
        n_components=umap_cfg.get("n_components", 2),
        metric=umap_cfg.get("metric", "euclidean"),
        random_state=random_state,
    )
    X_2d = reducer.fit_transform(X)

    fig, ax = plt.subplots(figsize=(10, 7))
    unique_labels = sorted(set(labels))
    
    for label in unique_labels:
        mask = labels == label
        label_str = "Noise" if label == -1 else f"Cluster {label}"
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            label=label_str,
            alpha=0.6,
            edgecolors="k",
            linewidth=0.3,
            s=50
        )
    
    ax.set_xlabel("UMAP Dimension 1", fontsize=12)
    ax.set_ylabel("UMAP Dimension 2", fontsize=12)
    ax.set_title("Cluster Segmentation: UMAP Projection", fontsize=14)
    ax.legend(loc="best", frameon=True)
    ax.grid(True, alpha=0.3)

    out_path = out_dir / f"umap_scatter.{fmt}"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved UMAP scatter: {out_path}")


def plot_cluster_top_features(
    profile_df: pd.DataFrame,
    out_dir: Path,
    fmt: str,
    top_n: int
) -> None:
    """
    Generate horizontal bar charts showing top N features for each cluster.
    One figure per cluster.
    profile_df is in wide form with cluster_label as index and features as columns.
    """
    logger.info(f"Generating per-cluster bar charts (top {top_n} features)")
    
    # Convert long form to wide form for plotting
    profile_wide = profile_df.pivot(index="cluster_label", columns="feature", values="value")
    
    for cluster_id in profile_wide.index:
        row = profile_wide.loc[cluster_id]
        
        # Sort by absolute value and pick top N
        sorted_feats = row.abs().sort_values(ascending=False).head(top_n)
        top_features = sorted_feats.index.tolist()
        top_values = row.loc[top_features].values

        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ["green" if v >= 0 else "red" for v in top_values]
        ax.barh(top_features, top_values, color=colors, alpha=0.7, edgecolor="black")
        ax.set_xlabel("Feature Value (scaled)", fontsize=12)
        
        cluster_label = "Noise" if cluster_id == -1 else f"Cluster {cluster_id}"
        ax.set_title(f"{cluster_label} – Top {len(top_features)} Features", fontsize=14)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.grid(True, alpha=0.3, axis="x")

        out_path = out_dir / f"cluster_{cluster_id}_top_features.{fmt}"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.debug(f"Saved bar chart: {out_path}")


def maybe_write_csv(
    df: pd.DataFrame,
    out_path: Path,
    enabled: bool,
    label: str
) -> None:
    """Write DataFrame to CSV if enabled."""
    if not enabled:
        logger.debug(f"{label} CSV write disabled.")
        return
    
    logger.info(f"Writing {label} to {out_path}")
    ensure_dir(out_path.parent)
    df.to_csv(out_path, index=False)


def main() -> None:
    """
    Main orchestration:
    1. Load config and data from DB
    2. Select/train clustering algorithm
    3. Generate labels and profiles
    4. Write to DB (processed.cluster_labels, processed.cluster_profiles)
    5. Visualize and write artifacts
    6. Log summary
    """
    logger.info("=" * 70)
    logger.info("User Segmentation via Clustering (DB-first)")
    logger.info("=" * 70)

    # Load config
    cfg = load_config()
    seg_cfg = cfg.get("segmentation", {})
    prep_cfg = cfg.get("preprocessing", {})

    # Extract config
    id_col = prep_cfg.get("id_column", "user_id")
    random_state = prep_cfg.get("random_state", 42)
    algorithm = seg_cfg.get("algorithm", "kmeans").lower()
    
    # Paths
    figures_dir = Path(seg_cfg.get("figures_dir", "reports/figures/5_clusters"))
    labels_csv_path = Path(seg_cfg.get("labels_csv_path", "data/processed/cluster_labels.csv"))
    profiles_csv_path = Path(seg_cfg.get("profiles_csv_path", "data/processed/cluster_profiles.csv"))
    
    write_labels_csv = seg_cfg.get("write_labels_csv", True)
    write_profiles_csv = seg_cfg.get("write_profiles_csv", True)
    
    figure_format = seg_cfg.get("figure_format", "png")
    
    ensure_dir(figures_dir)

    # Read dataset from DB
    logger.info("Reading data from processed.clustering_dataset...")
    engine = get_engine()
    df = fetch_df("SELECT * FROM processed.clustering_dataset;", engine)
    
    logger.info(f"Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    # Identify ID column and feature matrix
    if id_col not in df.columns:
        logger.warning(f"ID column '{id_col}' not found; using index as IDs")
        ids = pd.Series(range(len(df)), name=id_col)
        feature_cols = df.columns.tolist()
    else:
        ids = df[id_col].copy()
        feature_cols = [col for col in df.columns if col != id_col]
    
    X = df[feature_cols].values
    feature_names = feature_cols
    
    logger.info(f"Feature matrix: {X.shape[0]:,} users × {X.shape[1]} features")
    logger.info(f"Features: {feature_names}")

    # Algorithm-specific logic
    estimator = None
    selected_k = None
    diagnostics = {}

    if algorithm == "kmeans":
        k_sel_cfg = seg_cfg.get("k_selection", {})
        k_range_raw = k_sel_cfg.get("k_range", [2, 8])
        k_range = list(range(k_range_raw[0], k_range_raw[1] + 1))
        criterion = k_sel_cfg.get("criterion", "silhouette")
        sample_size = k_sel_cfg.get("sample_size")
        silhouette_metric = k_sel_cfg.get("silhouette_metric", "euclidean")

        kmeans_params = seg_cfg.get("kmeans", {})
        kmeans_rs_path = kmeans_params.get("random_state_from", "preprocessing.random_state")
        kmeans_rs = resolve_random_state(cfg, kmeans_rs_path)

        # Select k
        selected_k, diagnostics = select_k_kmeans(
            X, k_range, criterion, sample_size, kmeans_rs, silhouette_metric
        )

        # Train
        estimator = fit_kmeans(X, selected_k, kmeans_params, kmeans_rs)

        # Plot diagnostics
        plot_k_diagnostics(diagnostics, criterion, algorithm, figures_dir, figure_format)

    elif algorithm == "gmm":
        k_sel_cfg = seg_cfg.get("k_selection", {})
        k_range_raw = k_sel_cfg.get("k_range", [2, 8])
        k_range = list(range(k_range_raw[0], k_range_raw[1] + 1))
        criterion = k_sel_cfg.get("criterion", "silhouette")
        sample_size = k_sel_cfg.get("sample_size")
        silhouette_metric = k_sel_cfg.get("silhouette_metric", "euclidean")

        gmm_params = seg_cfg.get("gmm", {})
        gmm_rs_path = gmm_params.get("random_state_from", "preprocessing.random_state")
        gmm_rs = resolve_random_state(cfg, gmm_rs_path)

        # Select k
        selected_k, diagnostics = select_k_gmm(
            X, k_range, criterion, sample_size, gmm_rs, silhouette_metric, gmm_params
        )

        # Train
        estimator = fit_gmm(X, selected_k, gmm_params, gmm_rs)

        # Plot diagnostics
        plot_k_diagnostics(diagnostics, criterion, algorithm, figures_dir, figure_format)

    elif algorithm == "dbscan":
        dbscan_params = seg_cfg.get("dbscan", {})
        estimator = fit_dbscan(X, dbscan_params)

    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    # Get labels
    labels = get_labels(estimator, X, algorithm)
    unique_labels = sorted(set(labels))
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    n_noise = list(labels).count(-1)

    logger.info(f"Labeling completed: {n_clusters} clusters")
    if n_noise > 0:
        logger.info(f"  • {n_noise:,} noise points (label -1)")

    # Cluster size distribution
    label_counts = pd.Series(labels).value_counts().sort_index()
    sizes_summary = ", ".join([f"{lbl}={cnt}" for lbl, cnt in label_counts.items()])
    logger.info(f"Cluster sizes: {sizes_summary}")

    # Warn if degenerate
    if n_clusters == 1:
        logger.warning("Only 1 cluster found; segmentation may not be meaningful.")
    if algorithm == "dbscan" and n_noise > 0.5 * len(labels):
        logger.warning("More than 50% of points labeled as noise in DBSCAN.")

    # Build profiles (long form for DB)
    prof_cfg = seg_cfg.get("profiling", {})
    agg = prof_cfg.get("aggregate", "mean")
    profiles_long = build_profiles_long(feature_names, X, labels, agg)
    
    logger.info(f"Cluster profiles computed: {profiles_long.shape} (long form)")

    # Write labels to DB
    logger.info("Writing cluster_labels to processed.cluster_labels...")
    df_labels = pd.DataFrame({id_col: ids.values, "cluster_label": labels})
    df_labels.to_sql(
        "cluster_labels",
        schema="processed",
        con=engine,
        if_exists="replace",
        index=False,
        method="multi"
    )
    logger.info("Table processed.cluster_labels written successfully")
    
    # Create index on id_col
    execute_sql(
        f"CREATE INDEX IF NOT EXISTS ix_processed_cluster_labels_user_id ON processed.cluster_labels ({id_col});",
        engine
    )
    logger.info(f"Index created on {id_col}")

    # Write profiles to DB
    logger.info("Writing cluster_profiles to processed.cluster_profiles...")
    profiles_long.to_sql(
        "cluster_profiles",
        schema="processed",
        con=engine,
        if_exists="replace",
        index=False,
        method="multi"
    )
    logger.info("Table processed.cluster_profiles written successfully")
    
    # Create composite index on (cluster_label, feature)
    execute_sql(
        "CREATE INDEX IF NOT EXISTS ix_processed_cluster_profiles_cluster_feature ON processed.cluster_profiles (cluster_label, feature);",
        engine
    )
    logger.info("Index created on (cluster_label, feature)")

    # Optionally write CSVs
    maybe_write_csv(df_labels, labels_csv_path, write_labels_csv, "cluster_labels")
    maybe_write_csv(profiles_long, profiles_csv_path, write_profiles_csv, "cluster_profiles")

    # Visualizations
    viz_cfg = seg_cfg.get("visualization", {})

    if viz_cfg.get("use_pca", True):
        plot_pca_2d(feature_names, X, labels, figures_dir, figure_format, viz_cfg)

    if viz_cfg.get("use_umap", False):
        umap_cfg = viz_cfg.get("umap", {})
        umap_rs_path = umap_cfg.get("random_state_from", "preprocessing.random_state")
        umap_rs = resolve_random_state(cfg, umap_rs_path)
        plot_umap_2d(feature_names, X, labels, figures_dir, figure_format, umap_cfg, umap_rs)

    top_n = prof_cfg.get("top_n_features_per_cluster", 10)
    plot_cluster_top_features(profiles_long, figures_dir, figure_format, top_n)

    # Final summary
    logger.info("=" * 70)
    logger.info("✅ Segmentation completed")
    logger.info(f"   - Algorithm: {algorithm}  • Selected k: {selected_k if selected_k else 'N/A'}")
    logger.info(f"   - Users: {len(ids):,}  • Features: {X.shape[1]}")
    logger.info(f"   - Cluster sizes: {sizes_summary}")
    logger.info(f"   - DB tables: processed.cluster_labels, processed.cluster_profiles")
    
    labels_status = str(labels_csv_path) if write_labels_csv else "disabled"
    profiles_status = str(profiles_csv_path) if write_profiles_csv else "disabled"
    logger.info(f"   - Labels CSV: {labels_status}")
    logger.info(f"   - Profiles CSV: {profiles_status}")
    logger.info(f"   - Figures dir: {figures_dir}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

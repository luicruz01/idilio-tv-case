"""
src/modeling/train_predictive_models.py

Purpose: Train and evaluate classification models for churn and purchase prediction.
Generates evaluation metrics, visualizations, and optionally saves model artifacts.

Usage:
    python -m src.modeling.train_predictive_models [--save-models]
    OR
    python src/modeling/train_predictive_models.py [--save-models]
    
    Options:
        --save-models: Save trained models as .pkl files (default: False)
"""
import sys
from pathlib import Path

# Add project root to path for direct script execution
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

import argparse
import pandas as pd
import numpy as np
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, List
from loguru import logger

# Machine learning imports
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve, 
    roc_curve, f1_score, confusion_matrix, classification_report,
    precision_score, recall_score, accuracy_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Optional imports
try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    logger.warning("joblib not available - model saving will be disabled")

# Database utilities
from src.db.run_sql import fetch_df
from src.db.engine import get_engine


# Output directories
FIG_DIR = Path("reports/figures/6_models")
MODEL_DIR = Path("models")


def load_config() -> dict:
    """Load configuration from config.yaml."""
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def prepare_data(
    df: pd.DataFrame, 
    target_col: str, 
    id_column: str,
    config: dict
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Prepare features and target for modeling.
    
    Args:
        df: Full dataset
        target_col: Name of target column
        id_column: Name of ID column
        config: Configuration dictionary
    
    Returns:
        Tuple of (X, y, ids)
    """
    # Get all target columns
    all_targets = list(config["preprocessing"]["supervised"]["targets"].values())
    
    # Extract IDs
    ids = df[id_column].copy()
    
    # Separate features and target
    drop_cols = [id_column] + all_targets
    X = df.drop(columns=drop_cols, errors='ignore')
    y = df[target_col].copy()
    
    # Drop rows with missing target
    mask = ~y.isna()
    X = X[mask]
    y = y[mask]
    ids = ids[mask]
    
    # Keep only numeric features for now (categoricals should be OHE'd already)
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < len(X.columns):
        logger.warning(
            f"Dropping {len(X.columns) - len(numeric_cols)} non-numeric features. "
            "Ensure categorical features are one-hot encoded."
        )
        X = X[numeric_cols]
    
    # Handle any remaining NaNs in features
    if X.isna().any().any():
        logger.warning("Found NaN values in features, filling with 0")
        X = X.fillna(0)
    
    # Handle infinite values
    X = X.replace([np.inf, -np.inf], 0)
    
    logger.info(f"Prepared data: X shape {X.shape}, y shape {y.shape}")
    logger.info(f"Target distribution: {y.value_counts().to_dict()}")
    logger.info(f"Positive class rate: {y.mean():.2%}")
    
    return X, y, ids


def create_model(model_name: str, config: dict):
    """
    Create a model instance based on configuration.
    
    Args:
        model_name: Name of model ('logreg' or 'random_forest')
        config: Configuration dictionary
    
    Returns:
        Initialized model instance
    """
    random_state = config["preprocessing"]["random_state"]
    
    if model_name == "logreg":
        model = LogisticRegression(
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state
        )
        logger.info("Created Logistic Regression model")
    
    elif model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            min_samples_split=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state
        )
        logger.info("Created Random Forest model")
    
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    return model


def evaluate_model(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: dict
) -> Dict[str, float]:
    """
    Evaluate model performance with cross-validation and test set metrics.
    
    Args:
        model: Trained model
        X_train: Training features
        y_train: Training targets
        X_test: Test features
        y_test: Test targets
        config: Configuration dictionary
    
    Returns:
        Dictionary of evaluation metrics
    """
    metrics = {}
    
    # Cross-validation on training set
    cv_folds = config["modeling"]["cv"]
    random_state = config["preprocessing"]["random_state"]
    
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    
    metrics["cv_roc_auc_mean"] = cv_scores.mean()
    metrics["cv_roc_auc_std"] = cv_scores.std()
    
    # Test set predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    metrics["test_roc_auc"] = roc_auc_score(y_test, y_pred_proba)
    metrics["test_pr_auc"] = average_precision_score(y_test, y_pred_proba)
    metrics["test_accuracy"] = accuracy_score(y_test, y_pred)
    metrics["test_precision"] = precision_score(y_test, y_pred, zero_division=0)
    metrics["test_recall"] = recall_score(y_test, y_pred, zero_division=0)
    metrics["test_f1"] = f1_score(y_test, y_pred, zero_division=0)
    
    # Store predictions for plotting
    metrics["y_test"] = y_test
    metrics["y_pred"] = y_pred
    metrics["y_pred_proba"] = y_pred_proba
    
    return metrics


def plot_roc_curve(
    y_test: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    target_name: str,
    roc_auc: float,
    output_dir: Path
) -> None:
    """Plot and save ROC curve."""
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve: {target_name.replace("_", " ").title()} - {model_name.replace("_", " ").title()}', fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    output_path = output_dir / f"roc_{target_name}_{model_name}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved ROC curve: {output_path}")


def plot_pr_curve(
    y_test: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    target_name: str,
    pr_auc: float,
    output_dir: Path
) -> None:
    """Plot and save Precision-Recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
    
    # Baseline (random classifier)
    baseline = y_test.mean()
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2, label=f'PR curve (AUC = {pr_auc:.3f})')
    plt.axhline(y=baseline, color='k', linestyle='--', linewidth=1, label=f'Baseline ({baseline:.3f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall Curve: {target_name.replace("_", " ").title()} - {model_name.replace("_", " ").title()}', fontsize=14)
    plt.legend(loc="best", fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    output_path = output_dir / f"pr_{target_name}_{model_name}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved PR curve: {output_path}")


def plot_confusion_matrix(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    target_name: str,
    output_dir: Path
) -> None:
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        cbar=True,
        square=True,
        xticklabels=['Negative', 'Positive'],
        yticklabels=['Negative', 'Positive']
    )
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(f'Confusion Matrix: {target_name.replace("_", " ").title()} - {model_name.replace("_", " ").title()}', fontsize=14)
    plt.tight_layout()
    
    output_path = output_dir / f"cm_{target_name}_{model_name}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved confusion matrix: {output_path}")


def plot_feature_importance(
    model,
    feature_names: List[str],
    model_name: str,
    target_name: str,
    output_dir: Path,
    top_n: int = 20
) -> None:
    """Plot and save feature importances/coefficients."""
    if model_name == "logreg":
        # Logistic regression coefficients
        importances = np.abs(model.coef_[0])
        title_suffix = "Coefficient Magnitudes"
        filename_prefix = "coef"
    elif model_name == "random_forest":
        # Random forest feature importances
        importances = model.feature_importances_
        title_suffix = "Feature Importances"
        filename_prefix = "fi"
    else:
        logger.warning(f"Feature importance not implemented for {model_name}")
        return
    
    # Create DataFrame and sort
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).head(top_n)
    
    # Plot
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(importance_df)), importance_df['importance'].values)
    plt.yticks(range(len(importance_df)), importance_df['feature'].values)
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'Top {top_n} {title_suffix}: {target_name.replace("_", " ").title()} - {model_name.replace("_", " ").title()}', fontsize=14)
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    output_path = output_dir / f"{filename_prefix}_{target_name}_{model_name}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved feature importance plot: {output_path}")


def train_and_evaluate_target(
    df: pd.DataFrame,
    target_name: str,
    target_col: str,
    config: dict,
    save_models: bool = False
) -> pd.DataFrame:
    """
    Train and evaluate all models for a single target.
    
    Args:
        df: Full dataset
        target_name: Name of target (e.g., 'churn')
        target_col: Column name of target
        config: Configuration dictionary
        save_models: Whether to save model artifacts
    
    Returns:
        DataFrame with metrics for all models
    """
    logger.info("=" * 80)
    logger.info(f"Training models for target: {target_name} ({target_col})")
    logger.info("=" * 80)
    
    # Prepare data
    id_column = config["preprocessing"]["id_column"]
    X, y, ids = prepare_data(df, target_col, id_column, config)
    
    # Train/test split
    test_size = config["modeling"]["test_size"]
    random_state = config["preprocessing"]["random_state"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
    
    logger.info(f"Train set: {len(X_train)} samples, Test set: {len(X_test)} samples")
    logger.info(f"Train positive rate: {y_train.mean():.2%}, Test positive rate: {y_test.mean():.2%}")
    
    # Get models to train
    model_names = config["modeling"]["models"]
    
    metrics_list = []
    
    for model_name in model_names:
        logger.info("-" * 80)
        logger.info(f"Training {model_name}...")
        
        # Create and train model
        model = create_model(model_name, config)
        model.fit(X_train, y_train)
        logger.info(f"Model trained successfully")
        
        # Evaluate
        metrics = evaluate_model(model, X_train, y_train, X_test, y_test, config)
        
        # Log key metrics
        logger.info(f"CV ROC-AUC: {metrics['cv_roc_auc_mean']:.4f} (+/- {metrics['cv_roc_auc_std']:.4f})")
        logger.info(f"Test ROC-AUC: {metrics['test_roc_auc']:.4f}")
        logger.info(f"Test PR-AUC: {metrics['test_pr_auc']:.4f}")
        logger.info(f"Test F1: {metrics['test_f1']:.4f}")
        
        # Generate plots
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        
        plot_roc_curve(
            metrics['y_test'], 
            metrics['y_pred_proba'], 
            model_name, 
            target_name,
            metrics['test_roc_auc'],
            FIG_DIR
        )
        
        plot_pr_curve(
            metrics['y_test'],
            metrics['y_pred_proba'],
            model_name,
            target_name,
            metrics['test_pr_auc'],
            FIG_DIR
        )
        
        plot_confusion_matrix(
            metrics['y_test'],
            metrics['y_pred'],
            model_name,
            target_name,
            FIG_DIR
        )
        
        plot_feature_importance(
            model,
            X_train.columns.tolist(),
            model_name,
            target_name,
            FIG_DIR
        )
        
        # Save model if requested
        if save_models and JOBLIB_AVAILABLE:
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            model_path = MODEL_DIR / f"{target_name}_{model_name}.pkl"
            joblib.dump(model, model_path)
            logger.info(f"Saved model: {model_path}")
        
        # Collect metrics for summary
        metrics_row = {
            "target": target_name,
            "model": model_name,
            "cv_roc_auc_mean": metrics['cv_roc_auc_mean'],
            "cv_roc_auc_std": metrics['cv_roc_auc_std'],
            "test_roc_auc": metrics['test_roc_auc'],
            "test_pr_auc": metrics['test_pr_auc'],
            "test_accuracy": metrics['test_accuracy'],
            "test_precision": metrics['test_precision'],
            "test_recall": metrics['test_recall'],
            "test_f1": metrics['test_f1']
        }
        metrics_list.append(metrics_row)
    
    # Create metrics DataFrame
    metrics_df = pd.DataFrame(metrics_list)
    
    # Save metrics to CSV
    metrics_path = FIG_DIR / f"metrics_{target_name}.csv"
    metrics_df.to_csv(metrics_path, index=False)
    logger.info(f"Saved metrics: {metrics_path}")
    
    return metrics_df


def main(save_models: bool = False):
    """Main execution function."""
    logger.info("=" * 80)
    logger.info("SUPERVISED PREDICTIVE MODELING")
    logger.info("=" * 80)
    
    # Load configuration
    logger.info("Loading configuration...")
    config = load_config()
    
    # Create output directories
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {FIG_DIR}")
    
    # Get database engine
    engine = get_engine()
    
    # Load dataset
    logger.info("Loading dataset from processed.churn_purchase_dataset...")
    try:
        df = fetch_df("SELECT * FROM processed.churn_purchase_dataset;", engine=engine)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.error("Please ensure Phase 6 has been completed and run prepare_supervised_dataset.py first")
        return
    
    # Get targets
    targets = config["preprocessing"]["supervised"]["targets"]
    logger.info(f"Targets to model: {list(targets.keys())}")
    
    # Train models for each target
    all_metrics = []
    
    for target_name, target_col in targets.items():
        if target_col not in df.columns:
            logger.warning(f"Target column {target_col} not found in dataset, skipping {target_name}")
            continue
        
        target_metrics = train_and_evaluate_target(
            df, 
            target_name, 
            target_col, 
            config,
            save_models=save_models
        )
        all_metrics.append(target_metrics)
    
    # Combine all metrics
    if all_metrics:
        combined_metrics = pd.concat(all_metrics, ignore_index=True)
        
        # Save combined metrics
        combined_path = FIG_DIR / "metrics_all.csv"
        combined_metrics.to_csv(combined_path, index=False)
        logger.info(f"Saved combined metrics: {combined_path}")
        
        # Print summary
        logger.info("=" * 80)
        logger.info("MODELING SUMMARY")
        logger.info("=" * 80)
        logger.info("\n" + combined_metrics.to_string(index=False))
        
        # Best models
        logger.info("\n" + "=" * 80)
        logger.info("BEST MODELS BY TARGET")
        logger.info("=" * 80)
        for target_name in combined_metrics['target'].unique():
            target_data = combined_metrics[combined_metrics['target'] == target_name]
            best_by_roc = target_data.loc[target_data['test_roc_auc'].idxmax()]
            best_by_pr = target_data.loc[target_data['test_pr_auc'].idxmax()]
            
            logger.info(f"\n{target_name.upper()}:")
            logger.info(f"  Best ROC-AUC: {best_by_roc['model']} ({best_by_roc['test_roc_auc']:.4f})")
            logger.info(f"  Best PR-AUC: {best_by_pr['model']} ({best_by_pr['test_pr_auc']:.4f})")
    
    logger.info("=" * 80)
    logger.info("✓ Modeling complete!")
    logger.info(f"  Figures saved to: {FIG_DIR}")
    if save_models:
        logger.info(f"  Models saved to: {MODEL_DIR}")
    logger.info("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train predictive models for churn and purchase")
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Save trained models as .pkl files"
    )
    args = parser.parse_args()
    
    main(save_models=args.save_models)


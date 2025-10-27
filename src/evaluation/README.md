# Evaluation Module

Centralized evaluation utilities for segmentation (clustering) and supervised predictive models.

## Overview

This module provides tools to:
1. Evaluate clustering quality (Silhouette, Davies-Bouldin, Calinski-Harabasz scores)
2. Evaluate supervised model performance (ROC/PR curves, lift/gain, confusion matrices)
3. Generate comprehensive KPI reports with actionable insights

All evaluation functions read directly from PostgreSQL and save outputs to `reports/figures/`.

## Files

### `evaluate_segmentation.py`
**Purpose**: Compute cluster quality metrics and diagnostic plots

**Usage**:
```bash
source .venv/bin/activate
python src/evaluation/evaluate_segmentation.py
```

**Inputs**: 
- `processed.clustering_dataset` (DB table)
- `processed.cluster_labels` (DB table)

**Outputs**:
- `reports/figures/5_clusters/silhouette_scores.png` - Per-cluster silhouette distribution
- `reports/figures/5_clusters/cluster_sizes.png` - Bar plot of cluster sizes
- `reports/figures/5_clusters/pairplot_subset.png` - Feature pairplot colored by cluster
- (Optional) `analytics.cluster_quality` - Persisted metrics table

**Metrics**:
- Silhouette Score: [-1, 1], higher = better separation
- Davies-Bouldin Index: [0, ∞), lower = better clustering
- Calinski-Harabasz Index: [0, ∞), higher = better defined clusters

### `evaluate_models.py`
**Purpose**: Evaluate supervised learning models for churn and purchase prediction

**Usage**:
```bash
source .venv/bin/activate
python src/evaluation/evaluate_models.py
```

**Inputs**:
- `processed.churn_purchase_dataset` (DB table)
- Optional: prediction score columns (e.g., `churned_30d_pred`, `will_purchase_proba`)

**Outputs**:
- `reports/figures/6_models/roc_pr_{target}.png` - ROC and Precision-Recall curves
- `reports/figures/6_models/lift_gain_{target}.png` - Lift and Gain curves
- `reports/figures/6_models/confusion_matrix_{target}.png` - Confusion matrix heatmap
- `reports/figures/6_models/class_distribution_{target}.png` - Class balance (fallback if no scores)
- `reports/figures/6_models/metrics_{target}.csv` - Detailed metrics per target
- `reports/figures/6_models/metrics_all_targets.csv` - Combined metrics
- (Optional) `analytics.targets_summary` - Persisted summary table

**Metrics**:
- ROC AUC: Area under ROC curve
- PR AUC: Average Precision Score
- F1 Score @ 0.5 threshold
- Baseline accuracy and positive rate
- Lift curves showing model improvement over random

**Note**: Works with or without prediction scores. If scores are not available, creates baseline visualizations only.

## Configuration

Both scripts read from `src/config.yaml`:

```yaml
preprocessing:
  id_column: user_id

targets:
  churn: churned_30d
  purchase: will_purchase

reporting:
  figures_format: png

# Optional: enable persistence to analytics schema
analytics:
  cluster_quality: true
  targets_summary: true
```

## KPI Notebook

See `notebook/analytics/7.0.0_kpis_and_insights.ipynb` for a comprehensive executive summary that:
- Computes DAU/WAU/MAU from event data
- Calculates D1/D7/D30 retention rates
- Analyzes player behavior (next rate, exit rate, plays per session)
- Shows churn and monetization metrics
- Displays segmentation highlights
- Loads model performance snapshots
- Provides 5 actionable business insights

## Error Handling

All scripts include graceful error handling:
- Missing tables → Clear error message with instructions
- Missing columns → Skip that analysis with warning
- Invalid data → Log issue and continue where possible

## Idempotency

All evaluation functions are safe to re-run:
- Figures are overwritten with latest results
- CSV files are replaced
- Analytics tables append new runs (timestamped)

## Logging

All operations logged with `loguru`:
- INFO: Normal execution flow
- WARNING: Missing optional data
- ERROR: Critical failures requiring action
- SUCCESS: Completion confirmation

## Dependencies

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- loguru
- pyyaml
- sqlalchemy
- psycopg (for PostgreSQL)

Install via:
```bash
pip install -r requirements.txt
```

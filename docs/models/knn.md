# Model Report: Knn

## 1. Algorithm Overview
Description of Knn.

### Mathematical Intuition
K-Nearest Neighbors is a non-parametric instance-based classifier. It assigns class labels based on distance metrics (e.g. Euclidean distance $d(p, q) = \sqrt{\sum (p_i - q_i)^2}$) to the $K$ closest training vectors.

### Advantages
- High baseline stability.
- Interpretable parameters.

### Disadvantages
- Can struggle with highly complex, non-linear interactions without tuning.

## 2. Hyperparameters Tuned
The best parameters chosen via stratified GridSearchCV:
```json
{
    "algorithm": "auto",
    "leaf_size": 30,
    "metric": "manhattan",
    "metric_params": null,
    "n_jobs": null,
    "n_neighbors": 9,
    "p": 2,
    "weights": "uniform"
}
```

## 3. Evaluation Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.7765 |
| **Precision** | 0.7377 |
| **Recall** | 0.6522 |
| **F1 Score** | 0.6923 |
| **ROC-AUC** | 0.8341 |
| **Log Loss** | 1.0313 |
| **Matthews Correlation Coef (MCC)** | 0.5203 |
| **Cohen Kappa** | 0.5179 |
| **Training Time (Tuning)** | 0.31 s |
| **Prediction Time (per sample)** | 0.0893 ms |

## 4. Optimization Curves
The generated evaluation plots for this model are shown below:

### Confusion Matrix
![Confusion Matrix](../../results/plots/knn/confusion_matrix.png)

### ROC Curve
![ROC Curve](../../results/plots/knn/roc_curve.png)

### Precision Recall Curve
![Precision Recall Curve](../../results/plots/knn/precision_recall_curve.png)

### Learning Curve
![Learning Curve](../../results/plots/knn/learning_curve.png)

### Threshold Optimization Analysis
- Optimal Threshold (Max F1): **0.33** (F1 = 0.7260)
- Optimal Threshold (Youden J): **0.33** (F1 = 0.7260)
- Default 0.5 Threshold F1: **0.6923**

## 5. Feature Interpretations
Permutation importances indicate feature stability on the test split:

![Permutation Importance](../../results/plots/knn/permutation_importance.png)

SHAP explanation beeswarm plot showing impact directions:

![SHAP Beeswarm](../../results/plots/knn/shap_beeswarm.png)

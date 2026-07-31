# Model Report: Random Forest

## 1. Algorithm Overview
Description of Random Forest.

### Mathematical Intuition
Random Forests combine bagging (Bootstrap Aggregating) and random feature selection to construct an ensemble of independent Decision Trees. The final classification represents the majority vote across all trees, reducing variance and mitigating overfitting.

### Advantages
- High baseline stability.
- Interpretable parameters.

### Disadvantages
- Can struggle with highly complex, non-linear interactions without tuning.

## 2. Hyperparameters Tuned
The best parameters chosen via stratified GridSearchCV:
```json
{
    "bootstrap": true,
    "ccp_alpha": 0.0,
    "class_weight": null,
    "criterion": "gini",
    "max_depth": 7,
    "max_features": "sqrt",
    "max_leaf_nodes": null,
    "max_samples": null,
    "min_impurity_decrease": 0.0,
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "min_weight_fraction_leaf": 0.0,
    "monotonic_cst": null,
    "n_estimators": 50,
    "n_jobs": null,
    "oob_score": false,
    "random_state": 42,
    "verbose": 0,
    "warm_start": false
}
```

## 3. Evaluation Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.8101 |
| **Precision** | 0.8070 |
| **Recall** | 0.6667 |
| **F1 Score** | 0.7302 |
| **ROC-AUC** | 0.8520 |
| **Log Loss** | 0.4433 |
| **Matthews Correlation Coef (MCC)** | 0.5920 |
| **Cohen Kappa** | 0.5856 |
| **Training Time (Tuning)** | 4.61 s |
| **Prediction Time (per sample)** | 0.0692 ms |

## 4. Optimization Curves
The generated evaluation plots for this model are shown below:

### Confusion Matrix
![Confusion Matrix](../../results/plots/random_forest/confusion_matrix.png)

### ROC Curve
![ROC Curve](../../results/plots/random_forest/roc_curve.png)

### Precision Recall Curve
![Precision Recall Curve](../../results/plots/random_forest/precision_recall_curve.png)

### Learning Curve
![Learning Curve](../../results/plots/random_forest/learning_curve.png)

### Threshold Optimization Analysis
- Optimal Threshold (Max F1): **0.39** (F1 = 0.7714)
- Optimal Threshold (Youden J): **0.39** (F1 = 0.7714)
- Default 0.5 Threshold F1: **0.7302**

## 5. Feature Interpretations
Permutation importances indicate feature stability on the test split:

![Permutation Importance](../../results/plots/random_forest/permutation_importance.png)

Tree Feature Importance weights:

![Tree Importance](../../results/plots/random_forest/feature_importance.png)

SHAP explanation beeswarm plot showing impact directions:

![SHAP Beeswarm](../../results/plots/random_forest/shap_beeswarm.png)

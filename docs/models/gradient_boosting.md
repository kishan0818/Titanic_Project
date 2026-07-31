# Model Report: Gradient Boosting

## 1. Algorithm Overview
Description of Gradient Boosting.

### Mathematical Intuition
Gradient Boosting builds trees sequentially. Each new tree fits to the residuals (pseudo-residuals) of the previous step by optimizing a differentiable loss function using gradient descent in feature space.

### Advantages
- High baseline stability.
- Interpretable parameters.

### Disadvantages
- Can struggle with highly complex, non-linear interactions without tuning.

## 2. Hyperparameters Tuned
The best parameters chosen via stratified GridSearchCV:
```json
{
    "ccp_alpha": 0.0,
    "criterion": "friedman_mse",
    "init": null,
    "learning_rate": 0.1,
    "loss": "log_loss",
    "max_depth": 3,
    "max_features": null,
    "max_leaf_nodes": null,
    "min_impurity_decrease": 0.0,
    "min_samples_leaf": 1,
    "min_samples_split": 2,
    "min_weight_fraction_leaf": 0.0,
    "n_estimators": 200,
    "n_iter_no_change": null,
    "random_state": 42,
    "subsample": 1.0,
    "tol": 0.0001,
    "validation_fraction": 0.1,
    "verbose": 0,
    "warm_start": false
}
```

## 3. Evaluation Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.8156 |
| **Precision** | 0.8214 |
| **Recall** | 0.6667 |
| **F1 Score** | 0.7360 |
| **ROC-AUC** | 0.8014 |
| **Log Loss** | 0.5491 |
| **Matthews Correlation Coef (MCC)** | 0.6044 |
| **Cohen Kappa** | 0.5967 |
| **Training Time (Tuning)** | 5.25 s |
| **Prediction Time (per sample)** | 0.0302 ms |

## 4. Optimization Curves
The generated evaluation plots for this model are shown below:

### Confusion Matrix
![Confusion Matrix](../../results/plots/gradient_boosting/confusion_matrix.png)

### ROC Curve
![ROC Curve](../../results/plots/gradient_boosting/roc_curve.png)

### Precision Recall Curve
![Precision Recall Curve](../../results/plots/gradient_boosting/precision_recall_curve.png)

### Learning Curve
![Learning Curve](../../results/plots/gradient_boosting/learning_curve.png)

### Threshold Optimization Analysis
- Optimal Threshold (Max F1): **0.47** (F1 = 0.7460)
- Optimal Threshold (Youden J): **0.47** (F1 = 0.7460)
- Default 0.5 Threshold F1: **0.7360**

## 5. Feature Interpretations
Permutation importances indicate feature stability on the test split:

![Permutation Importance](../../results/plots/gradient_boosting/permutation_importance.png)

Tree Feature Importance weights:

![Tree Importance](../../results/plots/gradient_boosting/feature_importance.png)

SHAP explanation beeswarm plot showing impact directions:

![SHAP Beeswarm](../../results/plots/gradient_boosting/shap_beeswarm.png)

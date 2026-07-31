# Model Report: Decision Tree

## 1. Algorithm Overview
Description of Decision Tree.

### Mathematical Intuition
Decision Trees partition the feature space recursively by choosing splits that maximize Information Gain or reduce Gini impurity: $Gini = 1 - \sum (p_i)^2$. The result is a hierarchical set of decision rules.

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
    "class_weight": null,
    "criterion": "gini",
    "max_depth": 5,
    "max_features": null,
    "max_leaf_nodes": null,
    "min_impurity_decrease": 0.0,
    "min_samples_leaf": 1,
    "min_samples_split": 5,
    "min_weight_fraction_leaf": 0.0,
    "monotonic_cst": null,
    "random_state": 42,
    "splitter": "best"
}
```

## 3. Evaluation Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.7821 |
| **Precision** | 0.7679 |
| **Recall** | 0.6232 |
| **F1 Score** | 0.6880 |
| **ROC-AUC** | 0.7918 |
| **Log Loss** | 1.0630 |
| **Matthews Correlation Coef (MCC)** | 0.5301 |
| **Cohen Kappa** | 0.5234 |
| **Training Time (Tuning)** | 0.46 s |
| **Prediction Time (per sample)** | 0.0262 ms |

## 4. Optimization Curves
The generated evaluation plots for this model are shown below:

### Confusion Matrix
![Confusion Matrix](../../results/plots/decision_tree/confusion_matrix.png)

### ROC Curve
![ROC Curve](../../results/plots/decision_tree/roc_curve.png)

### Precision Recall Curve
![Precision Recall Curve](../../results/plots/decision_tree/precision_recall_curve.png)

### Learning Curve
![Learning Curve](../../results/plots/decision_tree/learning_curve.png)

### Threshold Optimization Analysis
- Optimal Threshold (Max F1): **0.33** (F1 = 0.6923)
- Optimal Threshold (Youden J): **0.62** (F1 = 0.6897)
- Default 0.5 Threshold F1: **0.6880**

## 5. Feature Interpretations
Permutation importances indicate feature stability on the test split:

![Permutation Importance](../../results/plots/decision_tree/permutation_importance.png)

Tree Feature Importance weights:

![Tree Importance](../../results/plots/decision_tree/feature_importance.png)

SHAP explanation beeswarm plot showing impact directions:

![SHAP Beeswarm](../../results/plots/decision_tree/shap_beeswarm.png)

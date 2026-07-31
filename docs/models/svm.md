# Model Report: Svm

## 1. Algorithm Overview
Description of Svm.

### Mathematical Intuition
Support Vector Machines find the optimal hyperplane that maximizes the margin between different classes. Using the kernel trick, features are mapped to a higher-dimensional space where classes are linearly separable.

### Advantages
- High baseline stability.
- Interpretable parameters.

### Disadvantages
- Can struggle with highly complex, non-linear interactions without tuning.

## 2. Hyperparameters Tuned
The best parameters chosen via stratified GridSearchCV:
```json
{
    "C": 0.1,
    "break_ties": false,
    "cache_size": 200,
    "class_weight": null,
    "coef0": 0.0,
    "decision_function_shape": "ovr",
    "degree": 3,
    "gamma": "auto",
    "kernel": "rbf",
    "max_iter": -1,
    "probability": true,
    "random_state": 42,
    "shrinking": true,
    "tol": 0.001,
    "verbose": false
}
```

## 3. Evaluation Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.7765 |
| **Precision** | 0.8085 |
| **Recall** | 0.5507 |
| **F1 Score** | 0.6552 |
| **ROC-AUC** | 0.8520 |
| **Log Loss** | 0.4498 |
| **Matthews Correlation Coef (MCC)** | 0.5186 |
| **Cohen Kappa** | 0.4985 |
| **Training Time (Tuning)** | 12.91 s |
| **Prediction Time (per sample)** | 0.0609 ms |

## 4. Optimization Curves
The generated evaluation plots for this model are shown below:

### Confusion Matrix
![Confusion Matrix](../../results/plots/svm/confusion_matrix.png)

### ROC Curve
![ROC Curve](../../results/plots/svm/roc_curve.png)

### Precision Recall Curve
![Precision Recall Curve](../../results/plots/svm/precision_recall_curve.png)

### Learning Curve
![Learning Curve](../../results/plots/svm/learning_curve.png)

### Threshold Optimization Analysis
- Optimal Threshold (Max F1): **0.30** (F1 = 0.7582)
- Optimal Threshold (Youden J): **0.30** (F1 = 0.7582)
- Default 0.5 Threshold F1: **0.7536**

## 5. Feature Interpretations
Permutation importances indicate feature stability on the test split:

![Permutation Importance](../../results/plots/svm/permutation_importance.png)

SHAP explanation beeswarm plot showing impact directions:

![SHAP Beeswarm](../../results/plots/svm/shap_beeswarm.png)

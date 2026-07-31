# Model Report: Logistic Regression

## 1. Algorithm Overview
Description of Logistic Regression.

### Mathematical Intuition
Logistic Regression applies the logistic sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$ to map arbitrary real-valued predictions $z = w^T x + b$ to a probability between 0 and 1. It optimizes coefficients by minimizing binary cross-entropy (log loss) using gradient descent.

### Advantages
- High baseline stability.
- Interpretable parameters.

### Disadvantages
- Can struggle with highly complex, non-linear interactions without tuning.

## 2. Hyperparameters Tuned
The best parameters chosen via stratified GridSearchCV:
```json
{
    "C": 10.0,
    "class_weight": null,
    "dual": false,
    "fit_intercept": true,
    "intercept_scaling": 1,
    "l1_ratio": null,
    "max_iter": 1000,
    "multi_class": "deprecated",
    "n_jobs": null,
    "penalty": "l2",
    "random_state": 42,
    "solver": "lbfgs",
    "tol": 0.0001,
    "verbose": 0,
    "warm_start": false
}
```

## 3. Evaluation Metrics

| Metric | Value |
|---|---|
| **Accuracy** | 0.8045 |
| **Precision** | 0.7931 |
| **Recall** | 0.6667 |
| **F1 Score** | 0.7244 |
| **ROC-AUC** | 0.8432 |
| **Log Loss** | 0.4635 |
| **Matthews Correlation Coef (MCC)** | 0.5799 |
| **Cohen Kappa** | 0.5746 |
| **Training Time (Tuning)** | 3.99 s |
| **Prediction Time (per sample)** | 0.0239 ms |

## 4. Optimization Curves
The generated evaluation plots for this model are shown below:

### Confusion Matrix
![Confusion Matrix](../../results/plots/logistic_regression/confusion_matrix.png)

### ROC Curve
![ROC Curve](../../results/plots/logistic_regression/roc_curve.png)

### Precision Recall Curve
![Precision Recall Curve](../../results/plots/logistic_regression/precision_recall_curve.png)

### Learning Curve
![Learning Curve](../../results/plots/logistic_regression/learning_curve.png)

### Threshold Optimization Analysis
- Optimal Threshold (Max F1): **0.41** (F1 = 0.7626)
- Optimal Threshold (Youden J): **0.41** (F1 = 0.7626)
- Default 0.5 Threshold F1: **0.7244**

## 5. Feature Interpretations
Permutation importances indicate feature stability on the test split:

![Permutation Importance](../../results/plots/logistic_regression/permutation_importance.png)

SHAP explanation beeswarm plot showing impact directions:

![SHAP Beeswarm](../../results/plots/logistic_regression/shap_beeswarm.png)

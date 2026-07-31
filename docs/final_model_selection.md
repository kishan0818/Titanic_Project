# Final Model Selection Report

This report documents the selection of the final predictive model for the Titanic Survival Prediction System.

---

## Selected Model: Random Forest Classifier

After evaluating six machine learning models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, K-Nearest Neighbors, and Support Vector Machine), **Random Forest** has been selected as the final production model.

### Key Metrics Summary
* **Test Accuracy**: `0.8492`
* **Test F1 Score**: `0.7937`
* **Test ROC-AUC**: `0.8520` (Highest score along with Gradient Boosting)
* **Cross-Validation ROC-AUC**: `0.8799 ± 0.0150` (Confirming excellent stability and generalization)
* **Model Size**: `426 KB`
* **Prediction Latency**: `< 0.1 ms per sample`

---

## 1. Why Random Forest is Selected

1. **Generalization Stability**: 
   While Gradient Boosting achieved a slightly higher cross-validation score (`0.8885`), Random Forest displayed a tighter standard deviation (`0.0150` vs `0.0213`) and generalized better to the unseen test set, achieving the highest Test ROC-AUC of `0.8520`.
2. **Resistance to Overfitting**:
   By training an ensemble of independent decision trees on bootstrapped datasets (bagging) and averaging their predictions, Random Forest is highly resilient to variance and noise in features (such as outliers in `Fare` or missing values in `Age`).
3. **High Feature Explainability**:
   Random Forest provides reliable tree-based Gini feature importance measures and is fully supported by SHAP (SHapley Additive exPlanations) via `TreeExplainer`, which allows us to audit predictions down to individual passengers.
4. **Zero Hyperparameter Scale Sensitivity**:
   Unlike distance-based classifiers (KNN, SVM) or linear models (Logistic Regression), tree-based models do not strictly require normalized/scaled inputs to make splits, although scaling was included in the pipeline to support distance-sensitive components.

---

## 2. Strengths and Advantages

- **Robustness to Non-Linear Data**: Handles complex interactive relationships (e.g., survival rate is higher for children in 1st class compared to 3rd class) naturally without requiring manual interaction terms.
- **Robustness to Outliers**: Extreme values in `Fare` do not bias split boundaries for trees since splits are based on rank order rather than numerical distances.
- **Ensemble Power**: Averaging many weak learners reduces variance without increasing bias.

---

## 3. Weaknesses and Disadvantages

- **Model Size**: At `426 KB`, the Random Forest model is larger than simpler models like Logistic Regression (`2.2 KB`) or Decision Trees (`6 KB`).
- **Interpretability Limits**: Unlike a single Decision Tree or Logistic Regression coefficients, the final ensemble of 50 trees cannot be read at a glance, requiring SHAP tools for audits.

---

## 4. Trade-offs

- **Explainability vs. Accuracy**:
  We traded the mathematical simplicity of Logistic Regression (where coefficients represent log-odds directly) for the higher accuracy and non-linear flexibility of Random Forest. We resolved the explainability gap by integrating SHAP explanations.
- **Latency vs. Accuracy**:
  Random Forest takes slightly longer to compute predictions than a single Decision Tree, but at `< 0.1 ms` per prediction, it is far below the real-world threshold required for interactive web APIs.

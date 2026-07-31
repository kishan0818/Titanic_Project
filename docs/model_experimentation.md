# Model Experimentation Report

This report documents the performance evaluation of the six machine learning algorithms trained for the Titanic Survival Prediction problem.

---

## 1. Logistic Regression
* **Algorithm Overview**: A linear classifier that fits coefficients to features by minimizing the binary cross-entropy loss, passing raw outputs through the sigmoid function.
* **Advantages**: Computationally efficient, highly interpretable, coefficients directly map to feature log-odds.
* **Disadvantages**: Cannot handle non-linear structures or feature interactions without manual feature engineering.
* **Performance**:
  - **Cross-Validation ROC-AUC**: `0.8549 ± 0.0210`
  - **Test Accuracy**: `0.8101`
  - **Test ROC-AUC**: `0.8465`
  - **Test F1 Score**: `0.7258`
* **Performance Rationale**: Performs well because demographic features like Sex and Pclass have strong linear correlations with survival, although it misses non-linear combinations (like age thresholds for specific classes).

---

## 2. Decision Tree
* **Algorithm Overview**: A non-parametric tree estimator that partitions data recursively based on splits that maximize Gini impurity decrease.
* **Advantages**: Fully interpretable, handles non-linear boundaries naturally, immune to outliers.
* **Disadvantages**: Prone to high variance and overfitting if splits are not pruned.
* **Performance**:
  - **Cross-Validation ROC-AUC**: `0.8490 ± 0.0218`
  - **Test Accuracy**: `0.8101`
  - **Test ROC-AUC**: `0.7939`
  - **Test F1 Score**: `0.7302`
* **Performance Rationale**: Suffers from high variance. Despite optimization, splits fitted on training features do not carry over smoothly to the test set, dropping its ROC-AUC to `0.7939`.

---

## 3. Random Forest
* **Algorithm Overview**: An ensemble of independent Decision Trees built on bootstrap samples, choosing a random subset of features for splits to reduce tree correlation.
* **Advantages**: High generalization ability, resilient to outliers, built-in feature importance calculations.
* **Disadvantages**: Higher memory footprint than single trees, acts as a "black box" requiring SHAP for explanation.
* **Performance**:
  - **Cross-Validation ROC-AUC**: `0.8799 ± 0.0150`
  - **Test Accuracy**: `0.8492`
  - **Test ROC-AUC**: `0.8520` (Highest score along with Gradient Boosting)
  - **Test F1 Score**: `0.7937`
* **Performance Rationale**: Excellent performance due to bagging. Averaging the outcomes of 50 decorrelated trees suppresses random variance, resulting in the highest accuracy and F1 score on the test set.

---

## 4. Gradient Boosting
* **Algorithm Overview**: A sequential ensemble that trains decision trees iteratively, fitting new trees to the negative gradients (residuals) of the loss function.
* **Advantages**: Highly accurate, handles complex feature interactions, often wins tabular competitions.
* **Disadvantages**: Sensitive to hyperparameter changes and overfitting if learning rates are too high.
* **Performance**:
  - **Cross-Validation ROC-AUC**: `0.8885 ± 0.0213`
  - **Test Accuracy**: `0.8212`
  - **Test ROC-AUC**: `0.8504`
  - **Test F1 Score**: `0.7419`
* **Performance Rationale**: Although it achieved the highest training CV score (`0.8885`), it suffered slightly higher generalization drop on the test set than Random Forest.

---

## 5. K-Nearest Neighbors (KNN)
* **Algorithm Overview**: An instance-based classifier that maps new instances to the majority class among its $K$ nearest neighbors in Euclidean distance.
* **Advantages**: Simple, non-parametric, requires no formal model training stage.
* **Disadvantages**: High inference latency, sensitive to feature scaling and distance metric choice.
* **Performance**:
  - **Cross-Validation ROC-AUC**: `0.8574 ± 0.0255`
  - **Test Accuracy**: `0.7989`
  - **Test ROC-AUC**: `0.8118`
  - **Test F1 Score**: `0.7180`
* **Performance Rationale**: Suffers from high dimensionality issues since dummy-encoded variables distort coordinate calculations.

---

## 6. Support Vector Machine (SVM)
* **Algorithm Overview**: Finds the hyperplanes that maximize class separation margins, using kernels to project inputs to higher dimensions.
* **Advantages**: Effective in high-dimensional spaces, robust to overfitting.
* **Disadvantages**: Requires careful tuning, computationally expensive for large datasets.
* **Performance**:
  - **Cross-Validation ROC-AUC**: `0.8557 ± 0.0196`
  - **Test Accuracy**: `0.8101`
  - **Test ROC-AUC**: `0.8353`
  - **Test F1 Score**: `0.7258`
* **Performance Rationale**: High margin boundaries provide good baseline stability, but lacks the interactive feature capabilities of Random Forest.

---

## Final Model Rationale
**Random Forest Classifier** was selected as the final production model. It provides the optimal balance:
1. **Highest Generalization**: Achieved `0.8520` ROC-AUC and `0.8492` Accuracy on the test set.
2. **Minimal Variance**: Tighter CV standard deviation (`0.0150`) compared to Gradient Boosting (`0.0213`).
3. **Auditable Interpretability**: Fully supported by SHAP, unlike SVM or KNN.

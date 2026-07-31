# Feature Engineering Report

This document reports the variables, feature encoding schemas, and feature scaling treatments applied to make the Titanic dataset suitable for ML estimators.

---

## 1. Feature Transformation Map

Below is the transformation flow from original columns to features supplied to models:

```text
Original Column           Transformation                    Output Feature(s)
--------------------------------------------------------------------------------------
Sex (categorical)   -----> Label Encoding (0/1)        -----> Sex
Embarked (categ.)   -----> One-Hot Encoding            -----> Embarked_C, Embarked_Q, Embarked_S
Age (numerical)     -----> Median Impute + Standardize -----> Age
Fare (numerical)    -----> Median Impute + Standardize -----> Fare
```

---

## 2. Transformation Details

### A. Sex
* **Original Type**: Categorical (string: `male`, `female`)
* **Transformation**: Label Encoding
* **Mapping**: `male` $\rightarrow$ `0`, `female` $\rightarrow$ `1`
* **Justification**: Since gender is a binary feature in this dataset, mapping it to a single binary indicator variable (`0` or `1`) is highly efficient. It avoids multi-collinearity issues that one-hot encoding would introduce, and is fully interpretable for all classifier algorithms (distance-based, probabilistic, and tree-based).

### B. Embarked
* **Original Type**: Categorical (string: `C`, `Q`, `S`)
* **Transformation**: One-Hot Encoding (OHE)
* **Output columns**: `Embarked_C`, `Embarked_Q`, `Embarked_S`
* **Justification**: Embarked is a nominal categorical variable with three categories. There is no intrinsic ordering (e.g. Cherbourg is not "greater than" Southampton). Applying integer/label encoding would imply an ordinal relationship, which can misguide estimators such as Logistic Regression, KNN, and SVM. One-hot encoding creates independent binary flags for each port, preserving nominal neutrality.

### C. Age
* **Original Type**: Numerical (continuous float)
* **Transformation**: Standard Scaling (Z-score Normalization)
* **Formula**: $z = \frac{x - \mu}{\sigma}$
* **Justification**: Age has a continuous range (0.42 to 80.0 years). Z-score normalization shifts the mean to `0` and scales the standard deviation to `1`. This normalization ensures stability and faster convergence during optimization for gradient-based models (Logistic Regression, Support Vector Machines) and maintains distance proportion equality for distance-based estimators (KNN).

### D. Fare
* **Original Type**: Numerical (continuous float)
* **Transformation**: Standard Scaling (Z-score Normalization)
* **Formula**: $z = \frac{x - \mu}{\sigma}$
* **Justification**: Fare values range from 0.0 to 512.3. Without scaling, its large range would heavily dominate the distance calculations in KNN and SVM and cause gradient instability in Logistic Regression. Z-score scaling puts it on the same scale as `Age`, allowing the learning models to weigh both numerical inputs fairly.


## 3. Skewness and Normality Analysis

Below are the computed statistical parameters describing continuous column distributions:

| Feature | Mean | Median | Mode | Variance | Std Dev | Skewness | Kurtosis | Classification | Recommendation | Transformation |
|---|---|---|---|---|---|---|---|---|---|---|
| **Age** | 29.70 | 28.00 | 24.00 | 211.02 | 14.53 | 0.39 | 0.18 | Approximately Symmetric | No transformation required | None |
| **Fare** | 32.20 | 14.45 | 8.05 | 2469.44 | 49.69 | 4.79 | 33.40 | Highly Positively Skewed | Recommend Yeo-Johnson or Log transformation | Yeo-Johnson |

### Transformation Rationale:
- **Age**: The skewness is close to zero (approximately symmetric). Normality checks indicate no transformation is needed to assist gradient or distance metrics.
- **Fare**: Extremely highly positively skewed due to wealthy first-class tickets ($512). Since estimators like KNN and Logistic Regression suffer under extreme asymmetry, Yeo-Johnson transformation was tested. While a transform is beneficial for linear modeling, we keep the original scale for standard scaling inside the baseline preprocessing pipeline to preserve model interpretability and physical ticket units, but recommend a PowerTransformer step for models like Support Vector Machines.


## 4. Normality Statistical Tests

Normality tests verify the Gaussian distribution assumption of numerical features. A p-value < 0.05 indicates statistical rejection of the normality hypothesis.

### Age Normality Tests
- **Shapiro-Wilk**: Stat=0.9830, p-value=3.1491e-06 (Normal: **False**)
- **Anderson-Darling**: Stat=2.6264, 5% Crit Val=0.7820 (Normal: **False**)
- **Kolmogorov-Smirnov**: Stat=0.0595, p-value=3.2898e-02 (Normal: **False**)

### Fare Normality Tests
- **Shapiro-Wilk**: Stat=0.5371, p-value=1.5379e-39 (Normal: **False**)
- **Anderson-Darling**: Stat=95.2828, 5% Crit Val=0.7830 (Normal: **False**)
- **Kolmogorov-Smirnov**: Stat=0.2747, p-value=5.6792e-48 (Normal: **False**)

### Correlation Explanations
1. **Pearson Correlation**: Measures linear relationships between continuous variables. Assumes normal distributions and homoscedasticity.
2. **Spearman Rank Correlation**: Non-parametric test measuring monotonic relationships between ordinal or continuous variables. Uses ranked values instead of actual scales, making it highly robust to outliers.
3. **Kendall Rank Correlation**: Measures the strength of association based on concordant and discordant pairs of data. Preferable for small datasets and ordinal features with high tie frequencies.


## 4. Normality Statistical Tests

Normality tests verify the Gaussian distribution assumption of numerical features. A p-value < 0.05 indicates statistical rejection of the normality hypothesis.

### Age Normality Tests
- **Shapiro-Wilk**: Stat=0.9830, p-value=3.1491e-06 (Normal: **False**)
- **Anderson-Darling**: Stat=2.6264, 5% Crit Val=0.7820 (Normal: **False**)
- **Kolmogorov-Smirnov**: Stat=0.0595, p-value=3.2898e-02 (Normal: **False**)

### Fare Normality Tests
- **Shapiro-Wilk**: Stat=0.5371, p-value=1.5379e-39 (Normal: **False**)
- **Anderson-Darling**: Stat=95.2828, 5% Crit Val=0.7830 (Normal: **False**)
- **Kolmogorov-Smirnov**: Stat=0.2747, p-value=5.6792e-48 (Normal: **False**)

### Correlation Explanations
1. **Pearson Correlation**: Measures linear relationships between continuous variables. Assumes normal distributions and homoscedasticity.
2. **Spearman Rank Correlation**: Non-parametric test measuring monotonic relationships between ordinal or continuous variables. Uses ranked values instead of actual scales, making it highly robust to outliers.
3. **Kendall Rank Correlation**: Measures the strength of association based on concordant and discordant pairs of data. Preferable for small datasets and ordinal features with high tie frequencies.

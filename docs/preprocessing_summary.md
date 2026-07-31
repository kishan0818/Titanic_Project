# Preprocessing Summary Report

This document details the complete preprocessing pipeline designed for the Titanic Survival Prediction System.

---

## 1. Dataset Overview
* **Observations**: `891` passenger records.
* **Initial Features**: `12` columns (including numerical, categorical, and text fields).
* **Target Variable**: `Survived` (Binary classification: `0` = Deceased, `1` = Survived).

---

## 2. Missing Value Imputation
We identified missing values in three columns:
- **Age**: `177` missing values (`19.87%`).
  - *Strategy*: Imputed using the **median** value of the training partition (`28.0` years).
  - *Justification*: The median is highly robust to the positive skewness of the age distribution.
- **Embarked**: `2` missing values (`0.22%`).
  - *Strategy*: Imputed using the **mode** (most frequent value) of the training partition (`S` = Southampton).
  - *Justification*: Since categorical features have no numerical distance, imputing the mode preserves the probability frequency of the port distribution.
- **Cabin**: `687` missing values (`77.10%`).
  - *Strategy*: Excluded from training features.
  - *Justification*: Exceeds the standard `70%` drop threshold. Imputing it would introduce immense noise.

---

## 3. Duplicate Analysis
- **Count**: `0` duplicate rows. All records are unique.
- **Action**: None required.

---

## 4. Outlier Detection & Retention
Outliers were identified on continuous columns using the **Interquartile Range (IQR)** method:
$$\text{IQR} = Q3 - Q1$$
$$\text{Lower Bound} = Q1 - 1.5 \times \text{IQR}$$
$$\text{Upper Bound} = Q3 + 1.5 \times \text{IQR}$$

- **Age Outliers**: `6` samples (`1.04%` of training data).
- **Fare Outliers**: `91` samples (`12.78%` of training data).
- **Retention Decision**: Retained all outliers.
- **Justification**: Extreme fares (e.g. $512) are authentic economic signals that directly correlated with passenger survival (first-class economic privilege).

---

## 5. Feature Encoding
- **Sex**: Ordinal encoded to binary values (`male` = 0, `female` = 1).
- **Embarked**: One-Hot Encoded into three dummy indicators (`Embarked_C`, `Embarked_Q`, `Embarked_S`) to prevent ordinal weight assumptions on non-ordinal port categories.

---

## 6. Feature Selection & Removal
The following columns were excluded from modeling features:
- `PassengerId`: Arbitrary index sequence.
- `Name`: String values with high cardinality (though title extraction is a future enhancement).
- `Ticket`: High cardinality alphanumeric strings with no direct structural meaning.
- `Cabin`: Dropped due to the excessive missing rate (`77.10%`).

---

## 7. Normalization and Scaling
- **Scaler**: `StandardScaler` was applied to continuous columns (`Age`, `Fare`) to center data around a mean of 0 with standard deviation of 1:
$$z = \frac{x - \mu}{\sigma}$$
- **Data Leakage Protection**: 
  > [!IMPORTANT]
  > Scaling is executed strictly **inside the Scikit-learn Pipeline after the train-test split**. 
  > If we scaled the entire dataset prior to splitting, statistics like mean ($\mu$) and variance ($\sigma$) from the test set would "leak" into the training split, leading to overly optimistic test performance that fails on new production data.

---

## 8. Train-Test Split Configuration
- **Partition Ratio**: `80/20` (712 train samples, 179 test samples).
- **Random State**: Seeded at `42` to ensure split reproducibility.
- **Stratification**: Enabled on target label `Survived`.
- **Justification**: Titanic survival classes are moderately imbalanced (38% survived vs 62% deceased). Stratified splitting ensures both partitions preserve this exact proportion, preventing training bias.

---

## 9. Pipeline Architecture
We leveraged Scikit-learn's `ColumnTransformer` and `Pipeline` abstractions:
- **`ColumnTransformer`**: Directs preprocessing routines (e.g. StandardScaler on numericals, OrdinalEncoder/OneHotEncoder on categoricals) to their respective columns in parallel.
- **`Pipeline`**: Chains preprocessing transformers sequentially with final model estimators.
- **Importance**: Ensures that all transformation parameters fit strictly on training splits and are automatically applied during inference (`predict`), preventing manual feature replication errors.

---

## 10. Final Modeling Features
The final feature space fed into the classifiers contains 9 dimensions:
1. `Pclass` (Integer ticket class: 1st, 2nd, 3rd)
2. `Sex` (Binary: 0 for male, 1 for female)
3. `Age` (Continuous, Standard Scaled)
4. `SibSp` (Integer count of siblings/spouses aboard)
5. `Parch` (Integer count of parents/children aboard)
6. `Fare` (Continuous, Standard Scaled)
7. `Embarked_C` (Binary port indicator)
8. `Embarked_Q` (Binary port indicator)
9. `Embarked_S` (Binary port indicator)

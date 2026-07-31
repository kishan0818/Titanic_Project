# Phase 1 Final Verification Checklist

This checklist validates the completion of the Setup, Exploratory Analysis, Preprocessing, and Visual reports prior to entering Phase 2.

- [x] **Raw data untouched**: Raw data copied and isolated under `data/raw/`; never modified directly.
- [x] **No data leakage**: Train-Test split is executed first; ColumnTransformer parameters are fit strictly on training features.
- [x] **Missing values handled**: SimpleImputer parameters (Age median, Embarked mode) computed and verified (0 missing values remaining).
- [x] **Outliers analysed**: Outlier boundaries computed using IQR on continuous variables; boxplots saved, outliers intentionally retained with documented justification.
- [x] **Skewness analysed**: Computed skewness/kurtosis indices; Yeo-Johnson transforms calculated and distribution plots saved.
- [x] **Normality tested**: Computed Shapiro-Wilk, Anderson-Darling, and Kolmogorov-Smirnov indicators.
- [x] **Features encoded**: Gender label encoded to 0/1; Embarked Port one-hot encoded.
- [x] **Pipeline saved**: Fitted preprocessor ColumnTransformer saved as `models/preprocessor.pkl`.
- [x] **Visualizations generated**: Overview, univariate, bivariate, multivariate, relationship, and target analysis plots saved in PNG, SVG, and PDF at 300 DPI.
- [x] **Profiling report generated**: Sweetviz automated HTML report compiled under `reports/sweetviz_report.html`.
- [x] **Documentation completed**: All markdown sheets created, checked, and placeholders resolved.

> **STATUS**: **READY FOR PHASE 2 MODEL TRAINING**

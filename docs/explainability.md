# Model Explainability Report

This report evaluates which features most strongly influence passenger survival predictions.

## 1. Feature Importances
We analyze permutation feature importances on the test split:

### Best Model: Random Forest
![Permutation Importance](../results/plots/random_forest/permutation_importance.png)

### Key Insights:
- **Sex**: Biological gender is the single most dominant factor driving predictions. Females have a significantly higher likelihood of survival.
- **Pclass**: Socio-economic ticket class plays a key role (1st Class has highest survival, 3rd Class has lowest).
- **Fare**: Higher ticket price correlates with upper decks and lifeboat access.
- **Age**: Elderly and children show non-linear impact.

## 2. SHAP (SHapley Additive exPlanations)
SHAP values indicate directional effects of input columns:

![SHAP Beeswarm](../results/plots/random_forest/shap_beeswarm.png)

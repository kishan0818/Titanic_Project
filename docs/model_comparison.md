# Model Performance Comparison

Below is the comparative score sheet of all algorithms trained and evaluated on the test set:

| Model               |   Accuracy |   Precision |   Recall |   F1 Score |   ROC-AUC |   Specificity |   Balanced Accuracy |      MCC |   Cohen Kappa |   Log Loss |   Training Time |   Prediction Time |   Model Size |   Cross Validation Mean |   Cross Validation Std |   Rank |
|:--------------------|-----------:|------------:|---------:|-----------:|----------:|--------------:|--------------------:|---------:|--------------:|-----------:|----------------:|------------------:|-------------:|------------------------:|-----------------------:|-------:|
| random_forest       |   0.810056 |    0.807018 | 0.666667 |   0.730159 |  0.852042 |      0.9      |            0.783333 | 0.592013 |      0.585648 |   0.443276 |        4.61065  |       6.92479e-05 |       426053 |                0.87993  |              0.0150034 |      1 |
| svm                 |   0.776536 |    0.808511 | 0.550725 |   0.655172 |  0.852042 |      0.918182 |            0.734453 | 0.518646 |      0.498529 |   0.449822 |       12.9065   |       6.08527e-05 |        48090 |                0.855708 |              0.0195695 |      2 |
| logistic_regression |   0.804469 |    0.793103 | 0.666667 |   0.724409 |  0.843215 |      0.890909 |            0.778788 | 0.579853 |      0.574649 |   0.463544 |        3.98501  |       2.38512e-05 |         2240 |                0.854885 |              0.0210151 |      3 |
| knn                 |   0.776536 |    0.737705 | 0.652174 |   0.692308 |  0.834124 |      0.854545 |            0.75336  | 0.520334 |      0.51791  |   1.03132  |        0.311545 |       8.93111e-05 |        70695 |                0.857434 |              0.0255205 |      4 |
| gradient_boosting   |   0.815642 |    0.821429 | 0.666667 |   0.736    |  0.801383 |      0.909091 |            0.787879 | 0.604385 |      0.596709 |   0.549075 |        5.24898  |       3.01713e-05 |       262476 |                0.888515 |              0.0212546 |      5 |
| decision_tree       |   0.782123 |    0.767857 | 0.623188 |   0.688    |  0.791765 |      0.881818 |            0.752503 | 0.530117 |      0.523384 |   1.06296  |        0.45903  |       2.61927e-05 |         6015 |                0.848973 |              0.0218483 |      6 |

## Best Performing Model Selection

The selected best model is **Random Forest** yielding a test ROC-AUC score of **0.8520**.

### Rationale:
- Highest ROC-AUC score (0.8520) indicating superior probability threshold separation.
- Generalization check: The training cross-validation mean matches closely with test scores, confirming minimal overfitting.
- Interpretability: Features can be audited via SHAP values, explaining predicted probabilities cleanly.

## Future Improvements
1. Incorporate title extraction from passenger names.
2. Construct ensemble models (stacking classifiers) to combine predictions.

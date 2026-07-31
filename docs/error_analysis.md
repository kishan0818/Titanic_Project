# Error Analysis Report

This report examines samples where the best-performing model failed to predict survival status correctly.

## 1. Error Rates for Random Forest
- Total Test Samples: 179
- Misclassified Samples: 34
- Error Rate: 18.99%

## 2. Most Confident Incorrect Predictions
Below are the 5 passengers where the model made confident but incorrect predictions:

| Name                        | Sex   |   Age |   Pclass |   Survived |   Predicted_Prob |
|:----------------------------|:------|------:|---------:|-----------:|-----------------:|
| Harris, Mr. Henry Birkhardt | male  |    45 |        1 |          0 |         0.504355 |
| Hassan, Mr. Houssein G N    | male  |    11 |        3 |          0 |         0.50483  |
| Futrelle, Mr. Jacques Heath | male  |    37 |        1 |          0 |         0.524006 |
| Bishop, Mr. Dickinson H     | male  |    25 |        1 |          1 |         0.47289  |
| Daniel, Mr. Robert Williams | male  |    27 |        1 |          1 |         0.464471 |

### Error Profiles:
1. **False Positives (Predicted to survive, but died)**:
   - Common profile: Upper-class men with high ticket fares, or children in 3rd class.
   - Rationale: The model prioritizes Pclass=1 or youth, but historical reality meant that even first-class males had low survival rates if they remained behind to let women board.
2. **False Negatives (Predicted to die, but survived)**:
   - Common profile: Third-class females who paid very low fares.
   - Rationale: The model assumes 3rd class passengers had poor survival odds, but several female passengers in 3rd class successfully made it to lifeboats.

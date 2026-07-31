import os
import time
import pickle
import random
import logging
from typing import Dict, Any, Tuple, List
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# Configure Logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/training.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("TitanicModelTraining")

def set_seeds(seed: int = 42) -> None:
    """Set random seeds for numpy, random, and model initializations."""
    random.seed(seed)
    np.random.seed(seed)
    logger.info(f"Random seeds set to {seed}")

def setup_directories() -> None:
    """Ensure directory structure for training outputs is present."""
    dirs = [
        "models",
        "results/metrics",
        "results/statistics",
        "results/plots",
        "results/comparison_plots",
        "results/reports",
        "results/experiment_logs",
        "docs/models"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    logger.info("Output directories verified.")

def load_data(data_path: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Load preprocessed encoded dataset and return features and target."""
    if not os.path.exists(data_path):
        logger.error(f"Data file not found at {data_path}")
        raise FileNotFoundError(f"Data file not found at {data_path}")
    df = pd.read_csv(data_path)
    logger.info(f"Encoded dataset loaded. Shape: {df.shape}")
    
    # Exclude metadata columns
    metadata_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    feature_cols = [col for col in df.columns if col not in metadata_cols + ['Survived']]
    
    X = df[feature_cols]
    y = df['Survived']
    logger.info(f"Features: {list(X.columns)}")
    return X, y

def get_preprocessor(numeric_features: List[str]) -> ColumnTransformer:
    """Create a ColumnTransformer scaler for numerical columns only."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('scaler', StandardScaler(), numeric_features)
        ],
        remainder='passthrough'
    )
    return preprocessor

def get_algorithms_and_grids() -> Dict[str, Tuple[Any, Dict[str, List[Any]]]]:
    """Return dictionary of models and their parameter grids for GridSearchCV."""
    # Note: parameters must be prefixed with 'model__' to match pipeline structure
    models = {
        "logistic_regression": (
            LogisticRegression(random_state=42, max_iter=1000),
            {
                "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "model__penalty": ["l2"],
                "model__solver": ["lbfgs", "liblinear"]
            }
        ),
        "decision_tree": (
            DecisionTreeClassifier(random_state=42),
            {
                "model__max_depth": [3, 5, 7, 10, None],
                "model__min_samples_split": [2, 5, 10],
                "model__criterion": ["gini", "entropy"]
            }
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42),
            {
                "model__n_estimators": [50, 100, 200],
                "model__max_depth": [3, 5, 7, 10],
                "model__min_samples_split": [2, 5, 10]
            }
        ),
        "gradient_boosting": (
            GradientBoostingClassifier(random_state=42),
            {
                "model__n_estimators": [50, 100, 200],
                "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
                "model__max_depth": [3, 4, 5]
            }
        ),
        "knn": (
            KNeighborsClassifier(),
            {
                "model__n_neighbors": [3, 5, 7, 9, 11, 15],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"]
            }
        ),
        "svm": (
            SVC(random_state=42, probability=True),
            {
                "model__C": [0.1, 1.0, 10.0, 100.0],
                "model__kernel": ["linear", "rbf"],
                "model__gamma": ["scale", "auto"]
            }
        )
    }
    return models

def run_model_tuning(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    preprocessor: ColumnTransformer
) -> Dict[str, Dict[str, Any]]:
    """Tune hyperparameters for all 6 models using GridSearchCV and save best checkpoints."""
    logger.info("Starting hyperparameter tuning with 5-Fold Stratified Cross Validation...")
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    algorithms = get_algorithms_and_grids()
    results = {}
    
    cv_records = []
    
    for name, (model, param_grid) in algorithms.items():
        logger.info(f"Tuning {name}...")
        
        # Build pipeline: Scaler + Estimator
        pipeline = Pipeline(steps=[
            ('scaler', preprocessor),
            ('model', model)
        ])
        
        # Grid Search with stratified 5-fold cross validation
        # Scoring metrics we track in Grid Search (refitting on ROC-AUC for balanced probability calibration)
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            return_train_score=False
        )
        
        start_time = time.time()
        grid_search.fit(X_train, y_train)
        elapsed_time = time.time() - start_time
        
        # Calculate CV statistics from cv_results_
        best_index = grid_search.best_index_
        
        # We perform stratified CV scoring to get other metrics (Accuracy, F1, Precision, Recall)
        # Using cross_validate on the best estimator is clean and ensures precise standard deviation
        from sklearn.model_selection import cross_validate
        cv_scores = cross_validate(
            grid_search.best_estimator_,
            X_train, y_train,
            cv=cv,
            scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
            n_jobs=-1
        )
        
        mean_acc = cv_scores['test_accuracy'].mean()
        std_acc = cv_scores['test_accuracy'].std()
        mean_prec = cv_scores['test_precision'].mean()
        std_prec = cv_scores['test_precision'].std()
        mean_rec = cv_scores['test_recall'].mean()
        std_rec = cv_scores['test_recall'].std()
        mean_f1 = cv_scores['test_f1'].mean()
        std_f1 = cv_scores['test_f1'].std()
        mean_roc = cv_scores['test_roc_auc'].mean()
        std_roc = cv_scores['test_roc_auc'].std()
        
        logger.info(f"Tuning {name} complete. Best Params: {grid_search.best_params_}")
        logger.info(f"CV ROC-AUC: {mean_roc:.4f} ± {std_roc:.4f} | Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
        
        # Save model pipeline
        model_path = os.path.join("models", f"tuned_{name}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(grid_search.best_estimator_, f)
            
        results[name] = {
            "best_params": grid_search.best_params_,
            "training_time": elapsed_time,
            "cv_metrics": {
                "accuracy_mean": mean_acc, "accuracy_std": std_acc,
                "precision_mean": mean_prec, "precision_std": std_prec,
                "recall_mean": mean_rec, "recall_std": std_rec,
                "f1_mean": mean_f1, "f1_std": std_f1,
                "roc_auc_mean": mean_roc, "roc_auc_std": std_roc
            }
        }
        
        # Add to cross-validation details list
        cv_records.append({
            "Model": name,
            "Mean Accuracy": mean_acc,
            "Std Accuracy": std_acc,
            "Mean Precision": mean_prec,
            "Std Precision": std_prec,
            "Mean Recall": mean_rec,
            "Std Recall": std_rec,
            "Mean F1": mean_f1,
            "Std F1": std_f1,
            "Mean ROC-AUC": mean_roc,
            "Std ROC-AUC": std_roc,
            "Tuning Time (s)": elapsed_time
        })
        
    # Save CV results tables
    df_cv = pd.DataFrame(cv_records)
    df_cv.to_csv("results/metrics/cross_validation_results.csv", index=False)
    df_cv.to_excel("results/metrics/cross_validation_results.xlsx", index=False)
    logger.info("Cross validation results exported to results/metrics/.")
    
    # Save hyperparameters info as json
    import json
    with open("results/metrics/best_hyperparameters.json", "w") as f:
        json.dump(results, f, indent=4)
        
    return results

def main() -> None:
    """Execute training pipeline."""
    set_seeds(42)
    setup_directories()
    
    try:
        # Load preprocessed encoded data
        X, y = load_data("data/processed/encoded.csv")
        
        # Stratified train-test split (80/20, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        logger.info(f"Train features: {X_train.shape}, Test features: {X_test.shape}")
        
        # Define scaler for numerical fields ONLY
        numeric_features = ['Age', 'Fare']
        preprocessor = get_preprocessor(numeric_features)
        
        # Execute GridSearch tuning
        run_model_tuning(X_train, y_train, preprocessor)
        
        logger.info("Phase 2 training script finished successfully.")
        
    except Exception as e:
        logger.exception("Fatal error in train.py script:")
        raise e

if __name__ == "__main__":
    main()

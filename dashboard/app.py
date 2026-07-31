import os
import pickle
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import streamlit as st
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
# pyrefly: ignore [missing-import]
import seaborn as sns
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.inspection import permutation_importance

# Set page configurations
st.set_page_config(
    page_title="Titanic Survival Prediction System",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS styling for premium look
st.markdown("""
<style>
    .main {
        background-color: #F8F9FA;
    }
    .kpi-card {
        background-color: #FFFFFF;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        text-align: center;
        border-top: 4px solid #1E88E5;
    }
    .kpi-value {
        font-size: 28px;
        font-weight: bold;
        color: #1E88E5;
    }
    .kpi-label {
        font-size: 14px;
        color: #757575;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load and split data
@st.cache_data
def load_and_split_data():
    df = pd.read_csv("data/processed/encoded.csv")
    metadata_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
    feature_cols = [col for col in df.columns if col not in metadata_cols + ['Survived']]
    
    X = df[feature_cols]
    y = df['Survived']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    return df, X_train, X_test, y_train, y_test

# Load data
df_encoded, X_train, X_test, y_train, y_test = load_and_split_data()

# Navigation
st.sidebar.title("🚢 Titanic System")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate Project",
    ["1. Home", "2. EDA Dashboard", "3. Preprocessing", "4. Model Experimentation", "5. Final Model", "6. Prediction"]
)

# ----------------- PAGE 1: HOME -----------------
if page == "1. Home":
    st.title("🚢 Titanic Survival Prediction System")
    st.markdown("### Production-Quality Machine Learning System Demonstration")
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        #### Project Overview
        The Titanic Survival Prediction System is an end-to-end Machine Learning project developed to predict passenger survival based on demographic, socio-economic, and travel characteristics. 
        
        #### Project Objective
        The objective of this project is to build a robust, reproducible, and explainable ML pipeline that handles:
        - Strict isolation between train and test splits to prevent data leakage.
        - Comprehensive hyperparameter tuning with GridSearchCV.
        - Exhaustive model auditing via SHAP values.
        - Deployment readiness using FastAPI and Docker.
        
        #### Data Pipeline Workflow
        1. **Phase 1: Setup & Preprocessing**: Data cleaning, imputation, and column transformations isolated strictly to the training fold.
        2. **Phase 2: Training & Evaluation**: GridSearchCV with 5-Fold Stratified CV, test evaluation across 6 models, selection of the best pipeline.
        3. **Phase 3: Deployment**: Interactive Streamlit Dashboard, FastAPI endpoints, Docker containerization.
        """)
    with col2:
        st.info("💡 **Dataset Summary**\n\n- **Rows**: 891\n- **Columns**: 12 (Raw)\n- **Target Class**: Survived (38.38% Survived, 61.62% Deceased)")
        st.success("✅ **Status**: Submission Ready Refactored Pipeline.")

# ----------------- PAGE 2: EDA DASHBOARD -----------------
elif page == "2. EDA Dashboard":
    st.title("📊 Exploratory Data Analysis Dashboard")
    st.markdown("---")
    
    # KPI Cards row
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown('<div class="kpi-card"><div class="kpi-value">891</div><div class="kpi-label">Total Passengers</div></div>', unsafe_allow_html=True)
    with kpi2:
        st.markdown('<div class="kpi-card"><div class="kpi-value">38.4%</div><div class="kpi-label">Survival Rate</div></div>', unsafe_allow_html=True)
    with kpi3:
        st.markdown('<div class="kpi-card"><div class="kpi-value">29.7 yrs</div><div class="kpi-label">Average Age</div></div>', unsafe_allow_html=True)
    with kpi4:
        st.markdown('<div class="kpi-card"><div class="kpi-value">$32.20</div><div class="kpi-label">Average Fare</div></div>', unsafe_allow_html=True)
        
    st.markdown("### Interactive Filters")
    col1, col2, col3 = st.columns(3)
    
    # Load raw dataset for original clean filters
    df_raw = pd.read_csv("data/raw/Titanic-Dataset.csv")
    
    with col1:
        gender_filter = st.multiselect("Gender", options=df_raw['Sex'].unique(), default=df_raw['Sex'].unique())
    with col2:
        class_filter = st.multiselect("Passenger Class (Pclass)", options=sorted(df_raw['Pclass'].unique()), default=sorted(df_raw['Pclass'].unique()))
    with col3:
        embarked_filter = st.multiselect("Port of Embarkation", options=df_raw['Embarked'].dropna().unique(), default=df_raw['Embarked'].dropna().unique())
        
    # Apply filters
    filtered_df = df_raw[
        (df_raw['Sex'].isin(gender_filter)) &
        (df_raw['Pclass'].isin(class_filter)) &
        (df_raw['Embarked'].fillna('S').isin(embarked_filter))
    ]
    
    st.markdown("---")
    
    # Plots grid
    col_plot1, col_plot2 = st.columns(2)
    
    with col_plot1:
        st.markdown("#### Survival Class Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x='Survived', data=filtered_df, palette='coolwarm', ax=ax, hue='Survived', legend=False)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Died (0)", "Survived (1)"])
        st.pyplot(fig)
        st.markdown("**Insight**: The dataset exhibits a moderate class imbalance, where approximately 62% of passengers did not survive.")
        
        st.markdown("#### Age Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(filtered_df['Age'].dropna(), bins=20, kde=True, color='teal', ax=ax)
        st.pyplot(fig)
        st.markdown("**Insight**: Age is roughly symmetric, centered around the late 20s. Children under 5 show higher relative survival peaks.")
        
    with col_plot2:
        st.markdown("#### Passenger Class (Pclass) Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x='Pclass', data=filtered_df, palette='viridis', ax=ax, hue='Pclass', legend=False)
        st.pyplot(fig)
        st.markdown("**Insight**: Third-class passengers comprise over 50% of the sample, which directly aligns with lower average ticket survival odds.")
        
        st.markdown("#### Ticket Fare Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(filtered_df['Fare'], bins=20, kde=True, color='purple', ax=ax)
        ax.set_xlim(0, 150)
        st.pyplot(fig)
        st.markdown("**Insight**: Fare is highly positively skewed, with most tickets costed under $30, while luxury outliers exceed $500.")

# ----------------- PAGE 3: PREPROCESSING -----------------
elif page == "3. Preprocessing":
    st.title("⚙️ Preprocessing Pipeline")
    st.markdown("---")
    
    st.markdown("""
    #### 1. Missing Values
    - **Age**: Imputed using **median** (`28.0` years) to protect against skewness.
    - **Embarked**: Imputed using **mode** (`S` Southampton).
    - **Cabin**: Excluded from training due to excessive missing values (`77.10%`).
    
    #### 2. Duplicate Detection
    - **Duplicate rows detected**: `0`. All observations are unique.
    
    #### 3. Outliers
    - Detected using the IQR method. Retained in full to preserve genuine economic trends (high luxury fares representing first class cabins).
    
    #### 4. Feature Encoding
    - `Sex` label encoded (`male` = 0, `female` = 1).
    - `Embarked` one-hot encoded (`Embarked_C`, `Embarked_Q`, `Embarked_S`).
    
    #### 5. Normalization & Scaling
    - `StandardScaler` was used for continuous columns (`Age`, `Fare`).
    
    > ⚠️ **CRITICAL DATA LEAKAGE PREVENTION WARNING**:  
    > Scaling is performed **strictly inside the Scikit-learn Pipeline after the train-test split**. Fitting the scaler on the test fold would leak statistical metrics (like test mean and variance), introducing optimistic evaluations that fail in production.
    """)

# ----------------- PAGE 4: MODEL EXPERIMENTATION -----------------
elif page == "4. Model Experimentation":
    st.title("🔬 Model Experimentation Summary")
    st.markdown("---")
    
    # Comparison table
    st.markdown("#### Metrics comparison of trained models")
    comp_df = pd.read_csv("results/metrics/model_comparison.csv")
    st.dataframe(comp_df, use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("### Interactive Model Diagnostics")
    selected_model_name = st.selectbox(
        "Choose an algorithm to display its evaluation charts:",
        ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "knn", "svm"]
    )
    
    # Model explanations
    model_explanations = {
        "logistic_regression": "Logistic Regression maps features linearly to survival probability using log-odds optimization.",
        "decision_tree": "Decision Tree builds recursive split paths. Highly visual but prone to variance.",
        "random_forest": "Random Forest builds multiple bagging trees to minimize variance and increase generalization.",
        "gradient_boosting": "Gradient Boosting builds sequential boosting trees to minimize loss residuals.",
        "knn": "K-Nearest Neighbors predicts class labels using proximity queries on the 9-dimensional space.",
        "svm": "Support Vector Machine projects coordinates to high dimensions to locate maximum margin hyperplanes."
    }
    
    st.markdown(f"**Brief Explanation**: {model_explanations.get(selected_model_name)}")
    
    # Load selected model pipeline
    model_path = f"models/tuned_{selected_model_name}.pkl"
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)
            
        preds = pipeline.predict(X_test)
        y_probs = pipeline.predict_proba(X_test)[:, 1]
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Confusion Matrix")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                        xticklabels=["Died", "Survived"], yticklabels=["Died", "Survived"])
            plt.ylabel("Actual")
            plt.xlabel("Predicted")
            st.pyplot(fig)
            
            st.markdown("#### Precision-Recall Curve")
            precision, recall, _ = precision_recall_curve(y_test, y_probs)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(recall, precision, color='blue', lw=2)
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            st.pyplot(fig)
            
        with col2:
            st.markdown("#### ROC Curve")
            fpr, tpr, _ = roc_curve(y_test, y_probs)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Area = {roc_auc_score(y_test, y_probs):.4f}')
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            st.pyplot(fig)
            
            # Draw dynamic Feature Importance
            st.markdown("#### Feature Importance")
            fig, ax = plt.subplots(figsize=(5, 4))
            model_est = pipeline.named_steps['model']
            
            if hasattr(model_est, 'feature_importances_'):
                # Extract clean names from scaler
                scaler = pipeline.named_steps['scaler']
                feature_names = [f.replace('scaler__', '').replace('remainder__', '') for f in scaler.get_feature_names_out()]
                importances = pd.Series(model_est.feature_importances_, index=feature_names).sort_values(ascending=True)
                importances.plot(kind='barh', color='teal', ax=ax)
            else:
                # Permutation importance fallback for SVM/KNN
                perm_res = permutation_importance(pipeline, X_test, y_test, n_repeats=5, random_state=42)
                importances = pd.Series(perm_res.importances_mean, index=X_test.columns).sort_values(ascending=True)
                importances.plot(kind='barh', color='teal', ax=ax)
            st.pyplot(fig)
            
        # Draw Learning Curve (with warning cached to speed up)
        @st.cache_data
        def get_learning_curve(model_name):
            # pyrefly: ignore [bad-unpacking]
            train_sizes, train_scores, val_scores = learning_curve(
                pipeline, X_train, y_train, cv=5, n_jobs=-1,
                train_sizes=np.linspace(0.1, 1.0, 5), scoring='accuracy'
            )
            return train_sizes, np.mean(train_scores, axis=1), np.mean(val_scores, axis=1)
            
        st.markdown("#### Learning Curve")
        t_sizes, t_mean, v_mean = get_learning_curve(selected_model_name)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t_sizes, t_mean, 'o-', color='r', label='Training Score')
        ax.plot(t_sizes, v_mean, 'o-', color='g', label='Cross-Validation Score')
        ax.set_xlabel("Training Sizes")
        ax.set_ylabel("Accuracy")
        ax.legend()
        st.pyplot(fig)
    else:
        st.error(f"Model file {model_path} not found.")

# ----------------- PAGE 5: FINAL MODEL -----------------
elif page == "5. Final Model":
    st.title("🏆 Final Model: Random Forest")
    st.markdown("---")
    
    st.markdown("""
    #### Why Random Forest was Selected:
    - **Generalization Robustness**: Best combination of high F1 Score (`0.7937`) and Test ROC-AUC (`0.8520`) with stable cross-validation standard deviations.
    - **Outlier Resilience**: Tree partitioning splits are immune to numerical distances, protecting predictions against highly skewed fare values.
    - **SHAP Auditing Support**: TreeExplainer support allows instant feature influence audits.
    """)
    
    # Get model comparison row for metrics
    comp_df = pd.read_csv("results/metrics/model_comparison.csv")
    rf_metrics = comp_df[comp_df['Model'] == 'random_forest'].iloc[0]
    
    st.markdown("#### Final Model Performance Metrics")
    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
    col_m1.metric("Accuracy", f"{rf_metrics['Accuracy']:.4f}")
    col_m2.metric("Precision", f"{rf_metrics['Precision']:.4f}")
    col_m3.metric("Recall", f"{rf_metrics['Recall']:.4f}")
    col_m4.metric("F1 Score", f"{rf_metrics['F1 Score']:.4f}")
    col_m5.metric("ROC-AUC", f"{rf_metrics['ROC-AUC']:.4f}")
    
    st.markdown("---")
    
    # Load final model visualizations
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Confusion Matrix")
        st.image("results/plots/final_model/confusion_matrix.png", use_container_width=True)
        st.markdown("#### Feature Importance")
        st.image("results/plots/final_model/feature_importance.png", use_container_width=True)
    with col2:
        st.markdown("#### ROC Curve")
        st.image("results/plots/final_model/roc_curve.png", use_container_width=True)
        st.markdown("#### SHAP Feature Summary")
        st.image("results/plots/final_model/shap_summary.png", use_container_width=True)
        
    st.markdown("---")
    
    # Dynamic Prediction Probability Distribution plot
    st.markdown("#### Prediction Probability Distribution")
    best_model_path = "models/best_model.pkl"
    if os.path.exists(best_model_path):
        with open(best_model_path, "rb") as f:
            pipeline = pickle.load(f)
        y_probs = pipeline.predict_proba(X_test)[:, 1]
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(y_probs, bins=15, kde=True, color='teal', ax=ax)
        ax.set_xlabel("Predicted Survival Probability")
        ax.set_ylabel("Count")
        st.pyplot(fig)

# ----------------- PAGE 6: PREDICTION -----------------
elif page == "6. Prediction":
    st.title("🔮 Make Survival Predictions")
    st.markdown("---")
    
    st.markdown("### Enter Passenger Characteristics")
    col1, col2 = st.columns(2)
    
    with col1:
        pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3])
        sex = st.selectbox("Gender", ["male", "female"])
        age = st.slider("Age (Years)", 0.42, 80.0, 28.0)
        embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])
    with col2:
        sibsp = st.number_input("Number of Siblings/Spouses Aboard", min_value=0, max_value=8, value=0)
        parch = st.number_input("Number of Parents/Children Aboard", min_value=0, max_value=6, value=0)
        fare = st.number_input("Ticket Fare ($)", min_value=0.0, max_value=512.32, value=14.45)
        
    if st.button("Submit Inference Request"):
        # Load final model pipeline
        best_model_path = "models/best_model.pkl"
        if os.path.exists(best_model_path):
            with open(best_model_path, "rb") as f:
                pipeline = pickle.load(f)
                
            # Map dummy categories for encoded file format matching encoded.csv features
            sex_mapped = 0 if sex == "male" else 1
            emb_c = 1 if embarked == "C" else 0
            emb_q = 1 if embarked == "Q" else 0
            emb_s = 1 if embarked == "S" else 0
            
            input_mapped = pd.DataFrame({
                "Pclass": [pclass],
                "Sex": [sex_mapped],
                "Age": [age],
                "SibSp": [sibsp],
                "Parch": [parch],
                "Fare": [fare],
                "Embarked_C": [emb_c],
                "Embarked_Q": [emb_q],
                "Embarked_S": [emb_s]
            })
            
            # Ensure correct columns order
            expected_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked_C', 'Embarked_Q', 'Embarked_S']
            input_mapped = input_mapped[expected_cols]
            
            prediction = pipeline.predict(input_mapped)[0]
            probability = pipeline.predict_proba(input_mapped)[0][1]
            
            st.markdown("---")
            if prediction == 1:
                st.success(f"🎉 **Survived!**")
                confidence = probability * 100
                st.markdown(f"**Survival Probability**: `{confidence:.2f}%`")
                st.markdown(f"**Auditable Confidence**: The Random Forest pipeline predicted survival with high socio-demographic indicators.")
            else:
                st.error(f"💀 **Deceased**")
                confidence = (1 - probability) * 100
                st.markdown(f"**Decease Probability**: `{confidence:.2f}%`")
                st.markdown(f"**Auditable Confidence**: The Random Forest pipeline predicted deceased status based on high-risk features.")
        else:
            st.error("best_model.pkl is missing. Please run model evaluation first.")

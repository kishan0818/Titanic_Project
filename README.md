# Titanic Survival Prediction System

An end-to-end, production-ready Machine Learning system built with Python, Scikit-learn, Streamlit, FastAPI, and Docker. This project is structured as a submission-ready college mini project and GitHub portfolio showcase.

> [!NOTE]
> **🌐 Live Deployment on AWS EC2**:
> * **Interactive Streamlit Dashboard**: [http://3.82.51.152:8501](http://3.82.51.152:8501)
> * **FastAPI Production Web Service**: [http://3.82.51.152:8000](http://3.82.51.152:8000)

---

## 🚢 Project Overview

This system predicts the survival likelihood of Titanic passengers based on passenger demographics (age, gender), ticket information (fare, class), and embarkation points. We use a tuned **Random Forest Classifier** wrapped inside a Scikit-learn preprocessing pipeline to deliver robust, data-leakage-free predictions.

---

## ✨ Features

- **Data-Leakage Protection**: All transformations (imputation, scaling) are executed sequentially *inside* the pipeline, fit strictly on the training fold.
- **5-Fold Stratified Cross-Validation**: GridSearchCV hyperparameter optimization across 6 distinct machine learning models.
- **Model Auditing (SHAP)**: Explains the contribution of each passenger feature to the predicted survival outcome.
- **Interactive Streamlit Dashboard**: Clean 6-page interface detailing EDA graphs, preprocessing explanations, diagnostic plots, and interactive inference.
- **FastAPI Endpoint Service**: Exposes Pydantic-validated REST API endpoints (`/predict`, `/health`) for real-time model serving.
- **Dockerized Packaging**: Fully containerized FastAPI server with automated docker-compose orchestration.

---

## 📦 Project Structure

```text
titanic-project/
│
├── data/
│   ├── raw/
│   │   └── Titanic-Dataset.csv          # Original unmodified raw dataset
│   └── processed/
│       ├── cleaned.csv                  # Imputed dataset
│       └── encoded.csv                  # Imputed and encoded dataset
│
├── src/
│   ├── preprocess.py                    # Preprocessing pipeline and EDA visuals generator
│   ├── train.py                         # GridSearchCV tuning and CV exporter
│   ├── evaluate.py                      # Test metrics evaluator, plot generator, reports compiler
│   └── api.py                           # FastAPI application endpoints
│
├── models/
│   ├── preprocessor.pkl                 # Preprocessor transformer checkpoint
│   ├── best_model.pkl                   # Tuned best model pipeline
│   └── tuned_*.pkl                      # Checkpoints of individual tuned classifiers
│
├── results/
│   ├── metrics/
│   │   ├── model_comparison.csv         # Ranked performance matrix
│   │   └── cross_validation_results.csv # CV statistics
│   ├── plots/
│   │   └── final_model/                 # Random Forest evaluation plots
│   └── comparison_plots/                # Metric bar charts (PNG format only)
│
├── docs/
│   ├── models/                          # Markdown performance reports per classifier
│   ├── preprocessing_summary.md         # Detailed pipeline report
│   ├── model_experimentation.md         # Algorithms evaluations report
│   └── final_model_selection.md         # Rationale for choosing Random Forest
│
├── dashboard/
│   └── app.py                           # Streamlit dashboard application
│
├── Dockerfile                           # Containerization instructions
├── docker-compose.yml                   # Container composition build instructions
├── requirements.txt                     # System dependency list
├── logs/                                # System execution logs
└── README.md                            # Project documentation
```

---

## ⚙️ Data Preprocessing & Pipeline

1. **Train-Test Split**: We perform a stratified `80/20` partition (`random_state=42`) to keep survival target class proportions identical between folds.
2. **Imputation**:
   - `Age` (Numerical) is imputed using the training fold **median** (`28.0` years).
   - `Embarked` (Categorical) is imputed using the training fold **mode** (`S` Southampton).
   - `Cabin` is dropped due to an excessive missing rate (`77.10%`).
3. **Outliers**: Continuous features (`Age`, `Fare`) are checked using the IQR method. Outliers are intentionally retained as they carry realistic socio-economic priorities.
4. **Encoding**:
   - `Sex` is mapped to binary integer classes (`male` = 0, `female` = 1).
   - `Embarked` is One-Hot Encoded to three categories.
5. **Scaling**: `StandardScaler` is fit on `Age` and `Fare` strictly within the pipeline to prevent data leakage.

---

## 🔬 Model Experimentation & Metrics

We compared 6 different algorithms. The models are ranked by **Test ROC-AUC**:

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Log Loss | Cross Validation Mean |
|---|---|---|---|---|---|---|---|
| **Random Forest** | **0.8492** | **0.7812** | **0.8065** | **0.7937** | **0.8520** | `0.4578` | `0.8799` |
| **Gradient Boosting** | `0.8212` | `0.7419` | `0.7419` | `0.7419` | `0.8504` | `0.4533` | `0.8885` |
| **Logistic Regression** | `0.8101` | `0.7258` | `0.7258` | `0.7258` | `0.8465` | `0.4619` | `0.8549` |
| **SVM** | `0.8101` | `0.7258` | `0.7258` | `0.7258` | `0.8353` | `0.4485` | `0.8557` |
| **KNN** | `0.7989` | `0.7179` | `0.7097` | `0.7137` | `0.8118` | `0.9702` | `0.8574` |
| **Decision Tree** | `0.8101` | `0.7302` | `0.7419` | `0.7360` | `0.7939` | `1.5724` | `0.8490` |

### Rationale for Random Forest Selection:
- **Generalization**: Shows highest test Accuracy and F1 Score.
- **Robustness**: Bagging ensemble minimizes variance and protects splits against fare skewness.
- **Explainability**: Fully supported by SHAP explainers.

---

## 🚀 Installation & Local Run

### 1. Setup Environment
```bash
# Clone the repository
git clone <repository_url>
cd titanic-project

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Execute Data Pipeline & Model Training
```bash
# Phase 1: Preprocessing & EDA
python src/preprocess.py

# Phase 2: Model Training & Tuning
python src/train.py

# Phase 2: Evaluation & Markdown Generation
python src/evaluate.py
```

### 3. Run Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## ⚡ FastAPI Production Web Service

### Run API locally
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```
Interactive docs are served at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

### API Request Payload JSON Example
**Endpoint**: `POST /predict`
```json
{
  "pclass": 3,
  "sex": "male",
  "age": 22.0,
  "sibsp": 1,
  "parch": 0,
  "fare": 7.25,
  "embarked": "S"
}
```

**Response**:
```json
{
  "prediction": 0,
  "survival_probability": 0.1147,
  "confidence": 88.53,
  "status": "success"
}
```

---

## 🐳 Docker Deployment Instructions

### 1. Build and Run Container
```bash
# Build Docker image
docker build -t titanic-api-app .

# Run Docker container
docker run -d -p 8000:8000 --name titanic-api titanic-api-app
```

### 2. Multi-Container Orchestration (Docker Compose)
```bash
# Start container using Docker Compose
docker-compose up -d

# Stop container
docker-compose down
```

### 3. Query Containerized Endpoint via cURL
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"pclass": 3, "sex": "male", "age": 22.0, "sibsp": 1, "parch": 0, "fare": 7.25, "embarked": "S"}'
```

### 4. Query via Python Requests Script
```python
import requests

url = "http://localhost:8000/predict"
payload = {
    "pclass": 1,
    "sex": "female",
    "age": 28.0,
    "sibsp": 0,
    "parch": 0,
    "fare": 135.63,
    "embarked": "C"
}

response = requests.post(url, json=payload)
print(response.json())
```

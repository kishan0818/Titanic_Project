import os
import pickle
import logging
from typing import Dict, Any
# pyrefly: ignore [missing-import]
from fastapi import FastAPI, HTTPException
# pyrefly: ignore [missing-import]
from pydantic import BaseModel, Field
import pandas as pd

# Configure Logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/api.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("TitanicFastAPI")

app = FastAPI(
    title="Titanic Survival Prediction API",
    description="Production-grade API endpoints to query passenger survival likelihood using a tuned Random Forest pipeline.",
    version="1.0.0"
)

# Global model container
model_pipeline = None

# Pydantic schema for request validation
class PassengerInferenceRequest(BaseModel):
    pclass: int = Field(..., ge=1, le=3, description="Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd)", example=3)
    sex: str = Field(..., description="Gender ('male' or 'female')", example="male")
    age: float = Field(..., ge=0.0, le=100.0, description="Age in years", example=22.0)
    sibsp: int = Field(..., ge=0, le=10, description="Number of siblings/spouses aboard", example=1)
    parch: int = Field(..., ge=0, le=10, description="Number of parents/children aboard", example=0)
    fare: float = Field(..., ge=0.0, le=1000.0, description="Passenger fare paid", example=7.25)
    embarked: str = Field(..., description="Port of Embarkation ('C', 'Q', or 'S')", example="S")

class PassengerInferenceResponse(BaseModel):
    prediction: int = Field(..., description="Predicted survival outcome (0 = Deceased, 1 = Survived)")
    survival_probability: float = Field(..., description="Survival probability score (between 0.0 and 1.0)")
    confidence: float = Field(..., description="Confidence percentage of the predicted outcome")
    status: str = Field(..., description="Auditable response status")

@app.on_event("startup")
def load_best_model() -> None:
    """Load the serialized Random Forest pipeline during application startup."""
    global model_pipeline
    model_path = "models/best_model.pkl"
    if not os.path.exists(model_path):
        logger.error(f"Best model pickle not found at {model_path}")
        raise FileNotFoundError(f"Best model pickle not found at {model_path}")
        
    try:
        with open(model_path, "rb") as f:
            model_pipeline = pickle.load(f)
        logger.info("Random Forest pipeline loaded successfully into API memory.")
    except Exception as e:
        logger.exception("Failed to load model pipeline during API startup:")
        raise e

@app.get("/")
def read_root() -> Dict[str, Any]:
    """Return API metadata description."""
    return {
        "status": "online",
        "service": "Titanic Survival Prediction System API",
        "version": "1.0.0",
        "documentation": "/docs"
    }

@app.get("/health")
def health_check() -> Dict[str, str]:
    """API health status probe."""
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Model pipeline is not loaded.")
    return {"status": "healthy"}

@app.post("/predict", response_model=PassengerInferenceResponse)
def predict_survival(request: PassengerInferenceRequest) -> PassengerInferenceResponse:
    """Predict survival outcome class, probability, and confidence for a passenger.

    Args:
        request (PassengerInferenceRequest): Validated passenger input features.

    Returns:
        PassengerInferenceResponse: Survival classification, probabilities, and confidence.
    """
    if model_pipeline is None:
        logger.error("Inference requested but model pipeline is uninitialized.")
        raise HTTPException(status_code=503, detail="Model pipeline is not loaded.")
        
    try:
        # Validate categorical strings
        sex_str = request.sex.lower().strip()
        if sex_str not in ['male', 'female']:
            raise HTTPException(status_code=422, detail="Gender must be 'male' or 'female'.")
            
        emb_str = request.embarked.upper().strip()
        if emb_str not in ['C', 'Q', 'S']:
            raise HTTPException(status_code=422, detail="Embarked must be 'C', 'Q', or 'S'.")
            
        # Map values to match dummy columns format expected by preprocessor
        sex_mapped = 0 if sex_str == 'male' else 1
        emb_c = 1 if emb_str == 'C' else 0
        emb_q = 1 if emb_str == 'Q' else 0
        emb_s = 1 if emb_str == 'S' else 0
        
        # Build query DataFrame with features exactly in order
        input_data = pd.DataFrame([{
            "Pclass": request.pclass,
            "Sex": sex_mapped,
            "Age": request.age,
            "SibSp": request.sibsp,
            "Parch": request.parch,
            "Fare": request.fare,
            "Embarked_C": emb_c,
            "Embarked_Q": emb_q,
            "Embarked_S": emb_s
        }])
        
        # Ensure column order
        expected_cols = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked_C', 'Embarked_Q', 'Embarked_S']
        input_data = input_data[expected_cols]
        
        # Inference
        prediction = int(model_pipeline.predict(input_data)[0])
        prob_survived = float(model_pipeline.predict_proba(input_data)[0][1])
        
        # Confidence calculation
        confidence = prob_survived if prediction == 1 else (1.0 - prob_survived)
        confidence_pct = float(confidence * 100)
        
        logger.info(f"Successful inference run. Prediction: {prediction}, Survival Probability: {prob_survived:.4f}")
        
        return PassengerInferenceResponse(
            prediction=prediction,
            survival_probability=prob_survived,
            confidence=confidence_pct,
            status="success"
        )
        
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.exception("Inference error encountered:")
        raise HTTPException(status_code=500, detail=f"Inference pipeline execution error: {str(e)}")

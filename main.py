import os
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Heart Disease Prediction API",
    description="ML API for predicting heart disease",
    version="1.0.0"
)


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

MODEL_PATH = "models/heart_disease_model.joblib"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)


# ============================================================
# INPUT DATA
# ============================================================

class PatientData(BaseModel):

    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def health_check():

    return {
        "status": "healthy",
        "message": "Heart Disease Prediction API is running",
        "model_loaded": True
    }


# ============================================================
# PREDICTION
# ============================================================

@app.post("/predict")
def predict(data: PatientData):

    try:

        input_data = [[
            data.age,
            data.sex,
            data.cp,
            data.trestbps,
            data.chol,
            data.fbs,
            data.restecg,
            data.thalach,
            data.exang,
            data.oldpeak,
            data.slope,
            data.ca,
            data.thal
        ]]

        # Predict
        prediction = int(
            model.predict(input_data)[0]
        )

        # Probability
        probabilities = model.predict_proba(
            input_data
        )[0]

        class_index = list(
            model.classes_
        ).index(prediction)

        probability = float(
            probabilities[class_index]
        )

        # Convert 0/1 into meaningful result
        if prediction == 1:
            label = "Heart Disease"
        else:
            label = "No Heart Disease"

        return {
            "prediction": prediction,
            "prediction_label": label,
            "probability": round(
                probability,
                4
            ),
            "status": "success"
        }

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
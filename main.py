"""
main.py

Email Spam Detection - FastAPI Backend
------------------------------------------
Loads the trained model + TF-IDF vectorizer (created by train_model.py)
and exposes a simple REST API used by the Streamlit frontend (app.py).

Endpoints:
    GET  /          -> basic status message
    GET  /health     -> health check
    POST /predict    -> predict Spam / Not Spam for a given message

Run:
    python -m uvicorn main:app --reload --port 8000

Docs:
    http://127.0.0.1:8000/docs
"""

import os
import re
import sys
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

MODEL_FILE = "spam_model.pkl"
VECTORIZER_FILE = "tfidf_vectorizer.pkl"

app = FastAPI(
    title="Email Spam Detection API",
    description="A simple FastAPI backend that classifies messages as Spam or Not Spam "
    "using a locally trained TF-IDF + Multinomial Naive Bayes model.",
    version="1.0.0",
)

# ---------------------------------------------------------------------
# Load model and vectorizer at startup
# ---------------------------------------------------------------------
if not os.path.exists(MODEL_FILE) or not os.path.exists(VECTORIZER_FILE):
    print("=" * 60)
    print("ERROR: Trained model files were not found.")
    print(f"Missing: {MODEL_FILE if not os.path.exists(MODEL_FILE) else ''} "
          f"{VECTORIZER_FILE if not os.path.exists(VECTORIZER_FILE) else ''}")
    print()
    print("Please train the model first by running, in order:")
    print("    python dataset.py")
    print("    python train_model.py")
    print("=" * 60)
    sys.exit(1)

model = joblib.load(MODEL_FILE)
vectorizer = joblib.load(VECTORIZER_FILE)


def clean_text(text: str) -> str:
    """
    Same basic text cleaning used during training in train_model.py.
    It is important that prediction-time cleaning matches training-time
    cleaning so the vectorizer sees text in the same format.
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class MessageRequest(BaseModel):
    message: str

    @field_validator("message")
    @classmethod
    def message_must_not_be_empty(cls, value: str) -> str:
        if value is None or value.strip() == "":
            raise ValueError("Message must not be empty.")
        return value


class PredictionResponse(BaseModel):
    message: str
    prediction: str
    confidence: float


@app.get("/")
def read_root():
    return {"message": "Email Spam Detection API is running"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict_message(request: MessageRequest):
    original_message = request.message

    cleaned = clean_text(original_message)
    if cleaned == "":
        raise HTTPException(
            status_code=400,
            detail="Message must contain readable text, not just symbols/whitespace.",
        )

    # Transform using the SAME TF-IDF vectorizer fitted during training
    features = vectorizer.transform([cleaned])

    # Predict class
    predicted_label = model.predict(features)[0]

    # Predict confidence using predict_proba (MultinomialNB supports this)
    confidence = 0.0
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        class_index = list(model.classes_).index(predicted_label)
        confidence = float(probabilities[class_index]) * 100

    prediction_label = "Spam" if predicted_label == "spam" else "Not Spam"

    return PredictionResponse(
        message=original_message,
        prediction=prediction_label,
        confidence=round(confidence, 2),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

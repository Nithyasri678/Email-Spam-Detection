"""
train_model.py

Email Spam Detection - Model Training Script
----------------------------------------------
Pipeline:
    Raw Message -> Basic Text Cleaning -> Train/Test Split ->
    TF-IDF Vectorization -> Multinomial Naive Bayes ->
    Prediction -> Evaluation -> Save model + vectorizer

Run:
    python train_model.py

Requires:
    spam_dataset.csv (created by dataset.py)

Produces:
    spam_model.pkl
    tfidf_vectorizer.pkl
"""

import os
import re
import sys
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

DATASET_FILE = "spam_dataset.csv"
MODEL_FILE = "spam_model.pkl"
VECTORIZER_FILE = "tfidf_vectorizer.pkl"


def clean_text(text: str) -> str:
    """
    Basic text cleaning:
      - Lowercase the text
      - Remove URLs
      - Remove non-alphanumeric characters (keep spaces)
      - Collapse multiple spaces
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset() -> pd.DataFrame:
    if not os.path.exists(DATASET_FILE):
        print(f"ERROR: '{DATASET_FILE}' not found.")
        print("Please run 'python dataset.py' first to generate the dataset.")
        sys.exit(1)

    df = pd.read_csv(DATASET_FILE)

    if "message" not in df.columns or "label" not in df.columns:
        print("ERROR: Dataset must contain 'message' and 'label' columns.")
        sys.exit(1)

    df.dropna(subset=["message", "label"], inplace=True)
    return df


def main():
    print("=" * 40)
    print("EMAIL SPAM DETECTION - MODEL TRAINING")
    print("=" * 40)
    print()

    df = load_dataset()
    print("Dataset loaded successfully.")

    # ---- Basic text cleaning ----
    df["clean_message"] = df["message"].apply(clean_text)
    df = df[df["clean_message"].str.len() > 0]

    X = df["clean_message"]
    y = df["label"]

    # ---- Train/Test split ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print()
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print()

    # ---- TF-IDF Vectorization ----
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2),
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # ---- Train Multinomial Naive Bayes ----
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    print("Model: Multinomial Naive Bayes")
    print()

    # ---- Predict ----
    y_pred = model.predict(X_test_tfidf)

    # ---- Evaluate ----
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label="spam", zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label="spam", zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label="spam", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1 Score : {f1 * 100:.2f}%")
    print()
    print("Confusion Matrix (rows = actual, columns = predicted):")
    print("                Predicted Ham   Predicted Spam")
    print(f"Actual Ham      {cm[0][0]:<15} {cm[0][1]}")
    print(f"Actual Spam     {cm[1][0]:<15} {cm[1][1]}")
    print()

    # ---- Save model and vectorizer ----
    joblib.dump(model, MODEL_FILE)
    joblib.dump(vectorizer, VECTORIZER_FILE)

    print(f"Saved trained model to: {os.path.abspath(MODEL_FILE)}")
    print(f"Saved TF-IDF vectorizer to: {os.path.abspath(VECTORIZER_FILE)}")
    print()
    print("Model training completed successfully!")
    print("=" * 40)


if __name__ == "__main__":
    main()

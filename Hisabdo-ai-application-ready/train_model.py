"""
train_model.py
---------------
STEP 1 of the HisabDo Smart Expense Categorization pipeline.

- Loads data/expenses_dataset.csv (description -> category)
- Converts descriptions to TF-IDF features
- Trains a Logistic Regression classifier
- Prints accuracy / precision / recall / F1
- Saves the trained model + vectorizer into model/

Run:
    python train_model.py
"""

import pandas as pd
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "data/expenses_dataset.csv"
MODEL_PATH = "model/model.pkl"
VECTORIZER_PATH = "model/vectorizer.pkl"
METRICS_PATH = "model/training_metrics.json"


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    df = df.dropna()
    print(f"Loaded {len(df)} labeled expenses across {df['category'].nunique()} categories.")

    X = df["description"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\nVectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    print("\nEvaluating on held-out test data...")
    y_pred = model.predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    report_text = classification_report(y_test, y_pred, zero_division=0)

    print(f"\nAccuracy: {accuracy:.2%}")
    print(report_text)

    print("Saving model and vectorizer to model/ ...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    with open(METRICS_PATH, "w") as f:
        json.dump({"accuracy": accuracy, "report": report}, f, indent=2)

    print("Done. Model artifacts saved:")
    print(f"  - {MODEL_PATH}")
    print(f"  - {VECTORIZER_PATH}")
    print(f"  - {METRICS_PATH}")


if __name__ == "__main__":
    main()

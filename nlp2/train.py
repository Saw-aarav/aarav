"""
Train script for Cardiff NLP TweetEval Sentiment Classification.
Trains TF-IDF + LogisticRegression and saves the artifacts for the UI.
"""
import os
import re
import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from utils import clean_tweet

def train_and_save():
    print("Loading dataset: cardiffnlp/tweet_eval (sentiment)...")
    ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
    
    label_names = ds["train"].features["label"].names
    print(f"Labels: {label_names}")
    
    X_train = ds["train"]["text"]
    y_train = ds["train"]["label"]
    
    X_val = ds["validation"]["text"]
    y_val = ds["validation"]["label"]
    
    X_test = ds["test"]["text"]
    y_test = ds["test"]["label"]
    
    print("Preprocessing tweets...")
    X_train_clean = [clean_tweet(t) for t in X_train]
    X_val_clean = [clean_tweet(t) for t in X_val]
    X_test_clean = [clean_tweet(t) for t in X_test]
    
    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_clean)
    X_val_tfidf = vectorizer.transform(X_val_clean)
    X_test_tfidf = vectorizer.transform(X_test_clean)
    
    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=2000, C=1.0)
    model.fit(X_train_tfidf, y_train)
    
    # Validation evaluation
    val_preds = model.predict(X_val_tfidf)
    val_acc = accuracy_score(y_val, val_preds)
    print(f"Validation Accuracy: {val_acc:.4f}")
    
    # Test evaluation
    test_preds = model.predict(X_test_tfidf)
    test_acc = accuracy_score(y_test, test_preds)
    print(f"Test Accuracy: {test_acc:.4f}")
    
    print("\nClassification Report:\n", classification_report(y_test, test_preds, target_names=label_names, zero_division=0))
    
    print("Saving trained model and vectorizer...")
    joblib.dump(model, "model.joblib")
    joblib.dump(vectorizer, "vectorizer.joblib")
    joblib.dump(label_names, "labels.joblib")
    print("Artifacts saved: model.joblib, vectorizer.joblib, labels.joblib")

if __name__ == "__main__":
    train_and_save()

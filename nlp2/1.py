# JANMAT: TF-IDF + Logistic Regression
# Dataset: Cardiff NLP TweetEval - Sentiment

import re
import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# --------------------------------
# 1. Load the dataset
# --------------------------------

print("Loading dataset...")
ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
print("\nDataset loaded successfully!")

print("Training samples:", len(ds["train"]))
print("Validation samples:", len(ds["validation"]))
print("Testing samples:", len(ds["test"]))

# Get label names from dataset
label_names = ds["train"].features["label"].names
print("\nLabel mapping:", label_names)

# --------------------------------
# 2. Separate text and labels
# --------------------------------

X_train = ds["train"]["text"]
y_train = ds["train"]["label"]

X_val = ds["validation"]["text"]
y_val = ds["validation"]["label"]

X_test = ds["test"]["text"]
y_test = ds["test"]["label"]

def clean_tweet(text):
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    return text.strip()

X_train_clean = [clean_tweet(t) for t in X_train]
X_val_clean = [clean_tweet(t) for t in X_val]
X_test_clean = [clean_tweet(t) for t in X_test]

# --------------------------------
# 3. Convert text into TF-IDF
# --------------------------------

print("\nConverting text into TF-IDF features...")
vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True,
)

X_train_tfidf = vectorizer.fit_transform(X_train_clean)
X_val_tfidf = vectorizer.transform(X_val_clean)
X_test_tfidf = vectorizer.transform(X_test_clean)

print("Training feature shape:", X_train_tfidf.shape)
print("Validation feature shape:", X_val_tfidf.shape)
print("Testing feature shape:", X_test_tfidf.shape)

# --------------------------------
# 4. Create Logistic Regression
# --------------------------------

model = LogisticRegression(
    max_iter=2000,
    C=1.0
)

# --------------------------------
# 5. Train the model
# --------------------------------

print("\nTraining model...")
model.fit(X_train_tfidf, y_train)
print("Training completed!")

# --------------------------------
# 6. Validation evaluation
# --------------------------------

val_predictions = model.predict(X_val_tfidf)
print("\nVALIDATION ACCURACY:")
print(accuracy_score(y_val, val_predictions))

# --------------------------------
# 7. Final test evaluation
# --------------------------------

test_predictions = model.predict(X_test_tfidf)
print("\nTEST ACCURACY:")
print(accuracy_score(y_test, test_predictions))

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1, 2],
        target_names=label_names,
        zero_division=0
    )
)

print("\nCONFUSION MATRIX:")
print(
    confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1, 2]
    )
)

# --------------------------------
# 8. Predict a new comment
# --------------------------------

new_comments = [
    "our indian governemern release new scheme for farmer",
    "The government has done an excellent job",
    "This policy is disappointing and ineffective",
    "The government announced a new education policy"
]

new_clean = [clean_tweet(c) for c in new_comments]
new_tfidf = vectorizer.transform(new_clean)
predictions = model.predict(new_tfidf)
probabilities = model.predict_proba(new_tfidf)

print("\nNEW COMMENT PREDICTIONS:")
for comment, prediction, prob in zip(new_comments, predictions, probabilities):
    print("\nComment:", comment)
    print("Predicted sentiment:", label_names[prediction], f"(Confidence: {prob[prediction]:.2%})")

# --------------------------------
# 9. Save artifacts for deployment / UI
# --------------------------------
print("\nSaving model, vectorizer, and labels...")
joblib.dump(model, "model.joblib")
joblib.dump(vectorizer, "vectorizer.joblib")
joblib.dump(label_names, "labels.joblib")
print("Saved successfully!")

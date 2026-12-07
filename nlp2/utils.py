import re
import joblib

def clean_tweet(text: str) -> str:
    """Cleans tweet text: removes mentions and URLs, and trims whitespace."""
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'http\S+|www\S+', '', text)
    return text.strip()

def load_pipeline(model_path="model.joblib", vectorizer_path="vectorizer.joblib"):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

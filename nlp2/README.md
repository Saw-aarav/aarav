# Sentiment Analysis Project (TweetEval)

This project trains and deploys a Sentiment Analysis system on the **Cardiff NLP TweetEval (Sentiment)** benchmark using TF-IDF and Logistic Regression.

## Issues Identified & Fixed in `1.py`

1. **Typo in Preprocessing Function Name**:
   - `def clearn_tweet(text):` contained a typo (`clearn` instead of `clean`). Fixed to `clean_tweet`.
2. **Inconsistent Inference Preprocessing**:
   - Training, validation, and test datasets were preprocessed using the regex cleaning function, but in section 8 (`predict a new comment`), raw text was passed directly to `vectorizer.transform(new_comments)` without cleaning. Fixed so comments pass through `clean_tweet`.
3. **No Model Persistence**:
   - The trained model and TF-IDF vectorizer were not saved to disk (`joblib.dump`), forcing full retraining on every run. Added automatic export to `model.joblib`, `vectorizer.joblib`, and `labels.joblib`.
4. **Missing Class Probabilities**:
   - Inference only produced discrete class labels without confidence scores. Added `predict_proba` output.

---

## Project Structure

- `1.py` / `train.py`: Model training script on `cardiffnlp/tweet_eval` dataset, evaluations, and artifact exporting.
- `app.py`: Streamlit Web User Interface with single-text real-time sentiment analysis, interactive confidence bars, and batch CSV predictions.
- `utils.py`: Shared text preprocessing (`clean_tweet`) and model loading functions.
- `requirements.txt`: Python package requirements.

---

## How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train and Export Model Artifacts
```bash
python 1.py
```
*(This will generate `model.joblib`, `vectorizer.joblib`, and `labels.joblib`)*

### 3. Launch the Streamlit Web UI
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

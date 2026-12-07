import streamlit as st
import joblib
import os
import re
import pandas as pd
from utils import clean_tweet

st.set_page_config(
    page_title="Tweet Sentiment Classifier",
    page_icon="💬",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
        color: #1E293B;
    }
    .sub-title {
        color: #64748B;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
    }
    .sentiment-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 1.1rem;
    }
    .badge-positive { background-color: #DEF7EC; color: #03543F; }
    .badge-neutral { background-color: #E1EFFE; color: #1E429F; }
    .badge-negative { background-color: #FDE8E8; color: #9B1C1C; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_artifacts():
    model_file = "model.joblib"
    vec_file = "vectorizer.joblib"
    labels_file = "labels.joblib"
    
    if not (os.path.exists(model_file) and os.path.exists(vec_file)):
        return None, None, None
    
    model = joblib.load(model_file)
    vectorizer = joblib.load(vec_file)
    if os.path.exists(labels_file):
        labels = joblib.load(labels_file)
    else:
        labels = ["negative", "neutral", "positive"]
    return model, vectorizer, labels

def main():
    st.markdown('<div class="main-title">💬 Tweet & Text Sentiment Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Cardiff NLP TweetEval (TF-IDF + Logistic Regression Classifier)</div>', unsafe_allow_html=True)

    model, vectorizer, labels = get_artifacts()

    if model is None or vectorizer is None:
        st.warning("⚠️ Trained model artifacts not found! Please train the model first by running `train.py` or `1.py`.")
        if st.button("🚀 Train Model Now"):
            with st.spinner("Training model on TweetEval dataset... (this may take 1-2 minutes)"):
                from train import train_and_save
                train_and_save()
                st.success("Model trained successfully! Reloading...")
                st.rerun()
        return

    # Tabs for Single Text and Batch Analysis
    tab1, tab2, tab3 = st.tabs(["🔍 Real-time Sentiment Analysis", "📁 Batch Prediction (CSV/List)", "ℹ️ Model Info & Details"])

    with tab1:
        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.subheader("Input Text")
            user_input = st.text_area(
                "Enter tweet or sentence to analyze:",
                value="The government has announced a progressive development policy for schools!",
                height=140
            )

            sample_texts = [
                "The government has announced a progressive development policy for schools!",
                "Terrible customer service and extremely delayed response. Very frustrated!",
                "The quarterly report meeting is scheduled for tomorrow at 10 AM.",
                "@twitter loving the new updates and smooth interface! http://example.com"
            ]

            st.write("Or pick a quick sample:")
            cols = st.columns(len(sample_texts))
            for i, sample in enumerate(sample_texts):
                if cols[i].button(f"Sample {i+1}", key=f"sample_{i}"):
                    user_input = sample

            analyze_btn = st.button("⚡ Analyze Sentiment", type="primary", use_container_width=True)

        with col2:
            st.subheader("Prediction Result")
            if user_input and (analyze_btn or user_input):
                cleaned = clean_tweet(user_input)
                vec = vectorizer.transform([cleaned])
                pred = model.predict(vec)[0]
                proba = model.predict_proba(vec)[0]
                pred_label = labels[pred].lower()

                # Sentiment badge color
                badge_class = "badge-neutral"
                emoji_icon = "😐"
                if "pos" in pred_label:
                    badge_class = "badge-positive"
                    emoji_icon = "😊"
                elif "neg" in pred_label:
                    badge_class = "badge-negative"
                    emoji_icon = "😡"

                st.markdown(f"""
                <div style="margin-bottom: 1rem;">
                    <strong>Predicted Class:</strong><br>
                    <span class="sentiment-badge {badge_class}">{emoji_icon} {pred_label.capitalize()}</span>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f"**Cleaned Text Used:** `{cleaned if cleaned else '(empty after cleaning)'}`")

                st.write("**Confidence Probabilities:**")
                prob_df = pd.DataFrame({
                    "Sentiment": [lbl.capitalize() for lbl in labels],
                    "Probability": proba
                })

                for _, row in prob_df.iterrows():
                    st.write(f"{row['Sentiment']}: {row['Probability']:.1%}")
                    st.progress(float(row['Probability']))

    with tab2:
        st.subheader("Batch Tweet Sentiment Analysis")
        st.write("Upload a CSV file with a `text` column or paste multiple tweets separated by new lines.")

        batch_input_type = st.radio("Choose input format:", ["Paste Lines", "Upload CSV"], horizontal=True)

        if batch_input_type == "Paste Lines":
            batch_text = st.text_area(
                "Enter one sentence per line:",
                value="I love the new design!\nService was awful and slow.\nMeeting starts at 2 pm.",
                height=150
            )
            if st.button("Analyze Batch"):
                lines = [line.strip() for line in batch_text.split("\n") if line.strip()]
                if lines:
                    cleaned_lines = [clean_tweet(l) for l in lines]
                    vecs = vectorizer.transform(cleaned_lines)
                    preds = model.predict(vecs)
                    probs = model.predict_proba(vecs)

                    results = []
                    for orig, cln, p, prb in zip(lines, cleaned_lines, preds, probs):
                        lbl = labels[p]
                        conf = prb[p]
                        results.append({
                            "Text": orig,
                            "Cleaned": cln,
                            "Sentiment": lbl.capitalize(),
                            "Confidence": f"{conf:.1%}"
                        })

                    res_df = pd.DataFrame(results)
                    st.dataframe(res_df, use_container_width=True)

                    csv = res_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="sentiment_predictions.csv",
                        mime="text/csv"
                    )
        else:
            uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
            if uploaded_file is not None:
                df = pd.read_csv(uploaded_file)
                st.write("Preview of uploaded data:", df.head())
                text_col = st.selectbox("Select text column to analyze:", df.columns)

                if st.button("Run Predictions on CSV"):
                    with st.spinner("Processing..."):
                        cleaned_list = [clean_tweet(str(t)) for t in df[text_col]]
                        vecs = vectorizer.transform(cleaned_list)
                        preds = model.predict(vecs)
                        probs = model.predict_proba(vecs)

                        df["Predicted_Sentiment"] = [labels[p].capitalize() for p in preds]
                        df["Confidence"] = [f"{probs[i][p]:.1%}" for i, p in enumerate(preds)]

                        st.success("Analysis complete!")
                        st.dataframe(df, use_container_width=True)

                        csv_out = df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            "📥 Download Augmented CSV",
                            data=csv_out,
                            file_name="analyzed_tweets.csv",
                            mime="text/csv"
                        )

    with tab3:
        st.subheader("Model & Architecture Information")
        st.markdown("""
        - **Dataset**: `cardiffnlp/tweet_eval` (Sentiment subset)
        - **Preprocessing**: Removes `@mentions`, URL hyperlinks, leading/trailing whitespace.
        - **Feature Extractor**: `TfidfVectorizer` (sublinear TF, n-gram range 1-2, max 50,000 features, min_df=2)
        - **Classifier**: `LogisticRegression` (L-BFGS, max_iter=2000, C=1.0)
        - **Classes**:
            - 0: Negative
            - 1: Neutral
            - 2: Positive
        """)

if __name__ == "__main__":
    main()

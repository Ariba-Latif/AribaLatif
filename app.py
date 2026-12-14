import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
st.set_page_config(page_title="BBC News Classification", page_icon="📰", layout="wide")


@st.cache_resource
def load_model():
    return (joblib.load(ROOT / "models" / "best_model.joblib"),
            joblib.load(ROOT / "models" / "tfidf_vectorizer.joblib"))


@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "dataset" / "BBC_News_Dataset.csv")


info = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
st.sidebar.title("📰 Navigation")
page = st.sidebar.radio("Go to", ["Home", "Dataset Explorer", "Text Preprocessing",
                                  "Model Comparison", "News Prediction"])
st.sidebar.caption("Ariba Latif · FA24-BBD-095")
st.title("BBC News Multiclass Classification System")

if page == "Home":
    st.write("This project reads a news article and assigns it to one of five categories "
             "using Natural Language Processing (NLP) and machine learning.")
    st.subheader("What is NLP?")
    st.write("NLP is the field that helps computers work with human language. Here, text is "
             "cleaned, turned into numbers and passed to a classifier.")
    st.subheader("Objectives")
    st.markdown("- Explore and clean the BBC News data\n- Convert text to TF-IDF features\n"
                "- Train and compare three models\n- Deploy the best one for live predictions")
    a, b, c = st.columns(3)
    a.metric("Articles", f"{info['rows']:,}")
    b.metric("Categories", len(info["classes"]))
    c.metric("Best model", info["best"])
    st.subheader("Categories")
    for col, name in zip(st.columns(5), ["💼 Business", "🎬 Entertainment", "🏛️ Politics", "⚽ Sport", "💻 Tech"]):
        col.info(name)

elif page == "Dataset Explorer":
    df = load_data()
    a, b, c, d = st.columns(4)
    a.metric("Records", f"{len(df):,}")
    b.metric("Classes", df[info["target"]].nunique())
    c.metric("Missing values", info["missing"])
    d.metric("Duplicate articles", info["duplicates"])
    st.write(f"Input column: **text** · Target column: **{info['target']}** · "
             f"{info['rows_used']:,} records used after removing duplicates.")
    st.dataframe(pd.DataFrame({"Column": df.columns, "Type": df.dtypes.astype(str).values}), hide_index=True)
    st.subheader("First five records")
    st.dataframe(df.head())
    st.image(str(RESULTS / "class_distribution.png"))

elif page == "Text Preprocessing":
    st.markdown("""
1. **Lowercase**: "Market" and "market" become the same word.
2. **Remove HTML tags and URLs**: they are not part of the story.
3. **Remove punctuation and symbols**: keeps only letters and numbers.
4. **Remove extra spaces and tokenize**: split the text into words.
5. **Remove stopwords**: drop very common words such as "the" and "is".
6. **Stemming**: cut words to a root, so "elected" and "elections" become "elect".

Numbers are kept because they can be useful in news.""")
    sample = st.text_area("Try your own text",
                          "<p>The Companies are REPORTING rising profits!</p> Read more: https://example.com")
    st.subheader("Cleaned text")
    st.code(clean_text(sample) or "(nothing left after cleaning)", language=None)

elif page == "Model Comparison":
    table = pd.read_csv(RESULTS / "model_comparison.csv")
    st.success(f"Best model: {info['best']} (test macro F1, then accuracy, then cross-validation; {info['test']} test articles)")
    st.dataframe(table, hide_index=True)
    a, b = st.columns(2)
    a.image(str(RESULTS / "accuracy_comparison.png"))
    b.image(str(RESULTS / "f1_comparison.png"))
    st.subheader("Confusion matrices")
    st.image(str(RESULTS / "confusion_matrix.png"))
    st.subheader("Classification reports")
    st.code((RESULTS / "classification_report.txt").read_text(encoding="utf-8"), language=None)

else:
    text = st.text_area("Paste a news article", height=280)
    if st.button("Predict", type="primary"):
        model, vectorizer = load_model()
        features = vectorizer.transform([clean_text(text)])
        if features.nnz == 0:
            st.warning("Please enter English news text. No known words were found.")
        else:
            label = model.predict(features)[0]
            st.success(f"This article looks like **{label}** news.")
            probs = pd.Series(model.predict_proba(features)[0], index=model.classes_).sort_values(ascending=False)
            st.metric("Model probability", f"{probs.iloc[0]:.1%}")
            st.bar_chart(probs)
            if len(text.split()) < 30:
                st.info("Short text gives less reliable results. Try a full article.")
            st.caption("The model always picks one of five categories, even for other topics.")

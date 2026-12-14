import json
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

s = json.loads(Path("results/summary.json").read_text())
t = pd.read_csv("results/model_comparison.csv")
classes = ", ".join(f"{k} {v}" for k, v in s["classes"].items())
cols = ["Model", "Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "F1 (weighted)", "CV macro F1 (train)"]
md = "|" + "|".join(cols) + "|\n|" + "---|" * len(cols) + "\n" + "".join(
    "|" + "|".join(str(r[c]) for c in cols) + "|\n" for _, r in t.iterrows())
choice = (f"{s['best']} was selected. It ties Linear SVM on test macro F1 and accuracy (4 decimals) "
          "and has the higher cross-validation macro F1. The differences between models are very small.")

readme = f"""# Multiclass News Article Classification Using NLP and Machine Learning
**Student:** Ariba Latif (FA24-BBD-095)

## Introduction and problem statement
News sites publish many articles, and sorting them by hand is slow. This project classifies an article as Business, Entertainment, Politics, Sport or Tech.

## Objectives
Explore the data, clean the text, build TF-IDF features, train and compare three models, save the best one and serve it with Streamlit.

## Dataset
- Assigned source: https://huggingface.co/datasets/SetFit/bbc-news
- Original: BBC corpus by D. Greene and P. Cunningham, https://derekgreene.com/bbc/ (see that page for usage terms; non-commercial research use).
- **Included CSV:** copied from the GitHub mirror https://github.com/mdsohaib/BBC-News-Classification because Hugging Face was not reachable while building. The text is already lowercased. To use the SetFit copy, run `python download_setfit.py`, then `python train_model.py` (results may change slightly; then update the figures in this README and the slides by running `python make_docs.py`).
- {s['rows']} records; input column `text`, target column `{s['target']}`.
- Missing values: {s['missing']}. Duplicate articles removed: {s['duplicates']}. Used: {s['rows_used']}.
- Class counts after cleaning: {classes}.

## Preprocessing
- Lowercasing: treats "Market" and "market" as one word.
- HTML and URL removal: removes markup and links that are not part of the story.
- Punctuation and symbol removal, extra-space removal: keeps letters and numbers only.
- Tokenization: splits text into words.
- Stopword removal: drops common words such as "the".
- Porter stemming: reduces words to a root form.

## TF-IDF
Term frequency measures how often a word appears in an article. Inverse document frequency lowers the weight of words found in many articles. Settings: {s['tfidf']}. The vectorizer is fitted on the training split only.

## Models and evaluation
Multinomial Naive Bayes, Logistic Regression and Linear SVM (calibrated to give probabilities). Stratified 80/20 split ({s['train']} train, {s['test']} test), random_state {s['seed']}. Metrics: accuracy, precision, recall, F1 (macro and weighted), classification report, confusion matrix, plus 5-fold cross-validation on the training data.

## Results
{md}
**Best model:** {choice}

Limitations: the articles date from 2004-2005, only five topics exist, and newer or off-topic text may be misclassified.

## Run in VS Code (Python 3.12)
Open the project folder, open a terminal, then:

    python -m venv .venv
    .venv\\Scripts\\activate          (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

The saved model is already included. To retrain: `python train_model.py`. To open the notebook, install the Jupyter extension (or `pip install notebook`).

## Upload to GitHub
1. Create an empty repository at https://github.com/new.
2. In the project folder run:

       git init
       git add .
       git commit -m "BBC News NLP project"
       git branch -M main
       git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
       git push -u origin main

## Deploy on Streamlit Community Cloud
1. Sign in at https://share.streamlit.io with GitHub.
2. Click **Create app** and choose your repository, branch `main`, main file `app.py`.
3. In **Advanced settings** choose Python 3.12, then click **Deploy**.
4. Open the link and test a prediction.

The app has not been deployed yet; these steps are for you to complete.
"""
Path("README.md").write_text(readme, encoding="utf-8")

p = Presentation()
p.slide_width, p.slide_height = Inches(13.333), Inches(7.5)
def slide(title, bullets=(), image=None, rows=None):
    sl = p.slides.add_slide(p.slide_layouts[5])
    h = sl.shapes.title
    h.left, h.top, h.width, h.height = Inches(.6), Inches(.35), Inches(12.1), Inches(1)
    h.text = title
    h.text_frame.paragraphs[0].font.size = Pt(32)
    h.text_frame.paragraphs[0].font.color.rgb = RGBColor(0xB8, 0, 0)
    if bullets:
        tf = sl.shapes.add_textbox(Inches(.8), Inches(1.7), Inches(11.7), Inches(5)).text_frame
        tf.word_wrap = True
        for i, b in enumerate(bullets):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text, para.space_after = "• " + b, Pt(16)
            para.font.size = Pt(22)
    if image:
        pic = sl.shapes.add_picture(image, 0, Inches(1.6), width=Inches(12.3))
        if pic.height > Inches(5.5):
            pic.width, pic.height = int(pic.width * Inches(5.5) / pic.height), Inches(5.5)
        pic.left = int((p.slide_width - pic.width) / 2)
    if rows:
        g = sl.shapes.add_table(len(rows), len(rows[0]), Inches(.6), Inches(1.9), Inches(12.1), Inches(2.4)).table
        g.columns[0].width = Inches(3.6)
        for j in range(1, len(rows[0])):
            g.columns[j].width = Inches(8.5 / (len(rows[0]) - 1))
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                g.cell(i, j).text = str(v)

slide("Multiclass News Article Classification", ["NLP and Machine Learning with Streamlit Deployment", "Ariba Latif", "Registration No: FA24-BBD-095"])
slide("Problem and Objectives", ["Sorting news articles by hand is slow", "Goal: predict one of five categories from the text", "Compare models and deploy the best one as a web app"])
slide("Dataset: BBC News", [f"{s['rows']} articles, input: text, target: {s['target']}", f"Missing values: {s['missing']}; duplicates removed: {s['duplicates']}; used: {s['rows_used']}", "Source: D. Greene and P. Cunningham BBC corpus (GitHub mirror copy)"])
slide("Class Distribution", image="results/class_distribution.png")
slide("Text Preprocessing", ["Lowercase; remove HTML tags and URLs", "Remove punctuation and extra spaces", "Tokenize and remove stopwords", "Porter stemming: elections becomes elect"])
slide("TF-IDF and Data Split", ["High weight: frequent in one article, rare in others", f"{s['features']} features using single words and word pairs", f"Stratified 80/20 split: {s['train']} train, {s['test']} test", "Vectorizer fitted on training data only"])
slide("Models", ["Multinomial Naive Bayes: fast word-probability model", "Logistic Regression: weighted linear classifier", "Linear SVM: finds wide boundaries between classes"])
slide("Model Comparison", rows=[cols[:5]] + [[r[c] for c in cols[:5]] for _, r in t.iterrows()])
slide("Confusion Matrices", image="results/confusion_matrix.png")
slide("Best Model", [f"Selected: {s['best']}", f"Test macro F1: {t.iloc[0]['F1 (macro)']}; accuracy: {t.iloc[0]['Accuracy']}", "Tied with Linear SVM on test scores; chosen by cross-validation", "Saved with joblib along with the vectorizer"])
slide("Streamlit Application", ["Home, Dataset Explorer, Preprocessing, Comparison, Prediction", "Loads the saved model, no retraining", "Shows predicted category and probabilities", "Ready for Streamlit Community Cloud"])
slide("Conclusion and Future Work", ["All three models perform well on this dataset", "Limit: old articles and only five topics", "Future: newer data and transformer models"])
p.save("presentation/NLP_Project_Presentation.pptx")

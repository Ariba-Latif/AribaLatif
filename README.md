# Multiclass News Article Classification Using NLP and Machine Learning
**Student:** Ariba Latif (FA24-BBD-095)

## Introduction and problem statement
News sites publish many articles, and sorting them by hand is slow. This project classifies an article as Business, Entertainment, Politics, Sport or Tech.

## Objectives
Explore the data, clean the text, build TF-IDF features, train and compare three models, save the best one and serve it with Streamlit.

## Dataset
- Assigned source: https://huggingface.co/datasets/SetFit/bbc-news
- Original: BBC corpus by D. Greene and P. Cunningham, https://derekgreene.com/bbc/ (see that page for usage terms; non-commercial research use).
- **Included CSV:** copied from the GitHub mirror https://github.com/mdsohaib/BBC-News-Classification because Hugging Face was not reachable while building. The text is already lowercased. To use the SetFit copy, run `python download_setfit.py`, then `python train_model.py` (results may change slightly; then update the figures in this README and the slides by running `python make_docs.py`).
- 2225 records; input column `text`, target column `category`.
- Missing values: 0. Duplicate articles removed: 99. Used: 2126.
- Class counts after cleaning: Business 503, Entertainment 369, Politics 403, Sport 504, Tech 347.

## Preprocessing
- Lowercasing: treats "Market" and "market" as one word.
- HTML and URL removal: removes markup and links that are not part of the story.
- Punctuation and symbol removal, extra-space removal: keeps letters and numbers only.
- Tokenization: splits text into words.
- Stopword removal: drops common words such as "the".
- Porter stemming: reduces words to a root form.

## TF-IDF
Term frequency measures how often a word appears in an article. Inverse document frequency lowers the weight of words found in many articles. Settings: {'max_features': '10000', 'ngram_range': '(1, 2)', 'min_df': '2', 'max_df': '0.9', 'sublinear_tf': 'True'}. The vectorizer is fitted on the training split only.

## Models and evaluation
Multinomial Naive Bayes, Logistic Regression and Linear SVM (calibrated to give probabilities). Stratified 80/20 split (1700 train, 426 test), random_state 42. Metrics: accuracy, precision, recall, F1 (macro and weighted), classification report, confusion matrix, plus 5-fold cross-validation on the training data.

## Results
|Model|Accuracy|Precision (macro)|Recall (macro)|F1 (macro)|F1 (weighted)|CV macro F1 (train)|
|---|---|---|---|---|---|---|
|Logistic Regression|0.9765|0.9793|0.9741|0.9764|0.9767|0.9795|
|Linear SVM|0.9765|0.9775|0.9755|0.9764|0.9766|0.9783|
|Multinomial Naive Bayes|0.9742|0.9744|0.9726|0.9733|0.9743|0.9742|

**Best model:** Logistic Regression was selected. It ties Linear SVM on test macro F1 and accuracy (4 decimals) and has the higher cross-validation macro F1. The differences between models are very small.

Limitations: the articles date from 2004-2005, only five topics exist, and newer or off-topic text may be misclassified.

## Run in VS Code (Python 3.12)
Open the project folder, open a terminal, then:

    python -m venv .venv
    .venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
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

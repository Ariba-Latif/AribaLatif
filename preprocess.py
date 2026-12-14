"""Text cleaning shared by training and the web app, so both treat text the same way."""
import html
import re
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_stem = lru_cache(maxsize=50000)(PorterStemmer().stem)


def clean_text(text: str) -> str:
    text = html.unescape(str(text)).lower()                # lowercase
    text = re.sub(r"<[^>]+>", " ", text)                   # HTML tags
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)     # URLs
    text = re.sub(r"[^a-z0-9\s]", " ", text)               # punctuation, symbols
    tokens = text.split()                                  # tokenize (also removes extra spaces)
    return " ".join(_stem(t) for t in tokens               # stopwords + stemming
                    if t not in ENGLISH_STOP_WORDS and len(t) > 1)

"""Optional: replace the CSV with the Hugging Face SetFit/bbc-news copy, then run train_model.py."""
from pathlib import Path
import pandas as pd

base = "https://huggingface.co/datasets/SetFit/bbc-news/resolve/main/"
df = pd.concat([pd.read_json(base + f, lines=True) for f in ("train.jsonl", "test.jsonl")], ignore_index=True)
print(df.shape, list(df.columns))
df.to_csv(Path(__file__).resolve().parent / "dataset" / "BBC_News_Dataset.csv", index=False)

"""Reproduce the abstract classifier's TF-IDF baseline from the committed snapshot."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

SNAPSHOT = Path(__file__).resolve().parent / "outputs/data/biorxiv_abstracts_preprocessed_20251021_135657.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SNAPSHOT)
    args = parser.parse_args()
    data = pd.read_csv(args.data, usecols=["abstract_preprocessed", "disease_label"])
    data = data.dropna().copy()
    data["abstract_preprocessed"] = data["abstract_preprocessed"].str.lower().str.split().str.join(" ")
    data["disease_label"] = data["disease_label"].astype(str).str.strip()
    data = data.loc[data["disease_label"].ne("")]
    data = data.loc[data["abstract_preprocessed"].ne("")]
    if data.groupby("abstract_preprocessed")["disease_label"].nunique().gt(1).any():
        parser.error("Identical abstracts have conflicting labels. Resolve the labels before splitting the data.")
    data = data.drop_duplicates("abstract_preprocessed")
    counts = data["disease_label"].value_counts()
    if len(counts) < 2 or counts.min() < 2 or (len(data) + 4) // 5 < len(counts):
        parser.error("Provide at least two labels with enough unique examples for a stratified 80/20 split.")
    split = train_test_split(
        data["abstract_preprocessed"].fillna(""), data["disease_label"],
        test_size=0.2, random_state=42, stratify=data["disease_label"],
    )
    train, test, train_labels, test_labels = split
    if set(train_labels) != set(test_labels):
        parser.error("The split omits a label. Add examples to the least frequent class.")
    baseline = make_pipeline(
        TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.8, sublinear_tf=True),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    predictions = baseline.fit(train, train_labels).predict(test)
    report = classification_report(test_labels, predictions, output_dict=True, zero_division=0)
    print(json.dumps({
        "per_label": {label: report[label] for label in sorted(set(test_labels))},
        "f1_macro": f1_score(test_labels, predictions, average="macro", zero_division=0),
        "training_examples": len(train),
        "test_examples": len(test),
        "accuracy": accuracy_score(test_labels, predictions),
        "f1_weighted": f1_score(test_labels, predictions, average="weighted"),
        "matthews_correlation": matthews_corrcoef(test_labels, predictions),
    }, indent=2))


if __name__ == "__main__":
    main()

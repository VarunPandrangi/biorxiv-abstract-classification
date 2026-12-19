"""Reproduce the abstract classifier's TF-IDF baseline from the committed snapshot."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, matthews_corrcoef
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline, make_union

SNAPSHOT = Path(__file__).resolve().parent / "outputs/data/biorxiv_abstracts_preprocessed_20251021_135657.csv"


class LogRatioSVM(ClassifierMixin, BaseEstimator):
    """Weight binary term presence by smoothed within-fold class log ratios."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Fit one label against the other labels.")
        def frequencies(label):
            counts = np.asarray(X[y == label].sum(axis=0)).ravel() + 1
            return counts / counts.sum()

        self.ratio_ = np.log(frequencies(self.classes_[1]) / frequencies(self.classes_[0]))
        self.estimator_ = LinearSVC(dual=True, random_state=42).fit(X.multiply(self.ratio_), y)
        return self

    def decision_function(self, X):
        return self.estimator_.decision_function(X.multiply(self.ratio_))

    def predict(self, X):
        return self.estimator_.predict(X.multiply(self.ratio_))


def ratio_classifier():
    return make_pipeline(CountVectorizer(ngram_range=(1, 2), binary=True),
                         OneVsRestClassifier(LogRatioSVM()))


def compare_models(baseline, text, labels, titles=None):
    candidate = make_pipeline(
        make_union(
            TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                            max_features=20000, sublinear_tf=True),
        ),
        LinearSVC(class_weight="balanced", dual=True, random_state=42),
    )
    folds = min(5, int(labels.value_counts().min()))
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    results = {"folds": folds, "examples": len(text)}
    models = [("word_logistic", baseline, text), ("word_character_svm", candidate, text)]
    models.append(("log_ratio_svm", ratio_classifier(), text))
    masked = mask_terms(text.to_frame("body"))["body"]
    models.append(("log_ratio_without_search_terms", ratio_classifier(), masked))
    if titles is not None and titles.str.strip().ne("").all():
        papers = pd.DataFrame({"title": titles, "body": text})
        models.append(("title_abstract_svm", paper_classifier(), papers))
        # Remove the three collection keywords from both fit and held-out documents.
        models.append(("without_search_terms", paper_classifier(), mask_terms(papers)))
    for name, model, inputs in models:
        # The whole pipeline must be fit inside each fold, including IDF weights.
        predicted = cross_val_predict(model, inputs, labels, cv=splitter)
        results[name] = {
            "correct": int((predicted == labels).sum()),
            "macro_f1": round(float(f1_score(labels, predicted, average="macro")), 5),
            "errors": [
                {"csv_record": int(index) + 1, "expected": truth, "predicted": guess}
                for index, truth, guess in zip(text.index, labels, predicted) if truth != guess
            ],
        }
    return results


def paper_classifier():
    """Keep short titles in a separate feature channel so long abstracts do not dilute them."""
    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    fragments = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                                max_features=20000, sublinear_tf=True)
    fields = ColumnTransformer([
        ("title", words, "title"), ("body", words, "body"), ("fragments", fragments, "body"),
    ])
    return make_pipeline(fields, LinearSVC(class_weight="balanced", dual=True, random_state=42))


def mask_terms(papers):
    pattern = r"(?i)\b(?:covid(?:[ -]?19)?|dengue|tuberculosis)\b"
    return papers.apply(lambda col: col.str.replace(pattern, " ", regex=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SNAPSHOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predict", metavar="TEXT", help="Classify one preprocessed abstract with the log-ratio SVM.")
    mode.add_argument("--compare", action="store_true", help="Run matched out-of-fold model evaluation.")
    args = parser.parse_args()
    fields = ["abstract_preprocessed", "disease_label"]
    data = pd.read_csv(args.data, usecols=lambda key: key in fields + ["title"])
    if "title" in data:
        data["title"] = data["title"].fillna("").astype(str)
    if not set(fields).issubset(data):
        parser.error("Supply abstract_preprocessed and disease_label columns.")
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
    if args.predict is not None:
        model = ratio_classifier().fit(data["abstract_preprocessed"], data["disease_label"])
        vector = model[0].transform([args.predict])
        if not vector.nnz:
            parser.error("No training vocabulary found. Supply a preprocessed abstract.")
        margins = model.decision_function([args.predict])[0]
        if len(model.classes_) == 2:
            margins = [-margins, margins]
        print(json.dumps({"label": model.predict([args.predict])[0],
                          "margins": dict(zip(model.classes_, margins))}, indent=2))
        return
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
    if args.compare:
        print(json.dumps(compare_models(baseline, data["abstract_preprocessed"], data["disease_label"], data.get("title")), indent=2))
        return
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

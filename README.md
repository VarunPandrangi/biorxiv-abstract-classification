# bioRxiv Abstract Classification

[Workflow overview](#workflow-overview) · [Quick check](#quick-check)

An NLP study comparing classical and biomedical transformer models on a balanced collection of 246 research abstracts. The code works with text, and the experiments evaluate subject categories assigned to abstracts.

## Reproduce the baseline

Use Python 3.11 or 3.12. The TF-IDF and logistic regression baseline runs on CPU using the versioned, preprocessed CSV. It prints metrics for a stratified 50-abstract test set without downloading models or fetching papers.

```bash
python -m pip install -r requirements-baseline.txt
python run_baseline.py
```

The baseline classified 49 of 50 test abstracts correctly. Macro F1 was 0.9804. Check the support and recall for each label in the JSON report. Each label has only 16 or 17 test examples. The script normalizes case and spacing before it checks for duplicates and conflicting labels.

## Cross-validation

Run `python run_baseline.py --compare` for the [five-fold comparison](comparison.json). Each abstract gets one prediction from a model that did not see it during training. The code fits each vocabulary and its weights inside the training fold.

| Method | Correct out of 246 | Macro F1 |
| --- | ---: | ---: |
| Word TF-IDF and logistic regression | 238 | 0.96747 |
| Word and character TF-IDF with a linear SVM | 239 | 0.97159 |
| Binary word and bigram counts with a log-ratio SVM | **243** | **0.98785** |
| Log-ratio SVM after removing search terms | 235 | 0.95523 |
| Separate title and abstract features with a linear SVM | 236 | 0.95937 |
| Title and abstract model after removing search terms | 230 | 0.93495 |

The log-ratio model learns how often a term occurs in one class relative to the other classes. It smooths both counts and gives each term one vote per paper. It fits one linear classifier per label. The title model adds a separate vocabulary for titles and did worse on this snapshot.

**Check for collection bias.** The collection keyword matches the label on every record. The models exclude that column. Removing COVID, COVID-19, COVID19, dengue and tuberculosis from the text before fitting and scoring cost the log-ratio model eight correct predictions. Related terms and abbreviations remain. The study measures agreement with collection labels. It cannot establish clinical accuracy.

Use `python run_baseline.py --predict "dengue virus infection mosquito vector"` to classify preprocessed text with all 246 training records. The output shows decision margins. They are not probabilities. Run `python -m unittest test_baseline` to check vocabulary isolation and masking.

This sample is too small to establish a reliable advantage. Check the misclassified examples in the report. Record numbers start at 1 after the CSV header. These scores use a different evaluation protocol from the 50-example holdout.

## Explore the experiments

| Artifact | Contents |
| --- | --- |
| [Original notebook](bioRxiv_Disease_Classification.ipynb) | Dataset construction, preprocessing, exploratory analysis, baseline, and transformer experiments |
| [Transformer notebook](Advanced_Biomedical_Transformer_Classification.ipynb) | Standalone phase 11 training and evaluation using the committed preprocessed data |
| [Saved metrics](outputs/data/phase11_model_comparison.csv) | Test-set results for biomedical transformers and weighted voting |
| [Project summary](outputs/PROJECT_SUMMARY.md) | Overview of the experiment outputs |

Run the notebooks from the repository root. The full workflow uses external model downloads and benefits from a GPU. The CPU baseline is a faster way to reproduce the classical experiment from the saved data.

## Recorded results

BioBERT, ClinicalBERT, BioLinkBERT, and the weighted ensemble each achieved **0.98 accuracy** on the same 50-example split. PubMedBERT achieved **0.90**. The small, balanced sample limits what these scores establish about generalization to different sources and topic mixes.

![Compare the saved phase 11 model scores.](outputs/plots/phase11_model_comparison.png)

![Review the saved scores for each class.](outputs/plots/phase11_per_class_performance.png)

## How the evaluation works

```mermaid
flowchart LR
  A["246 versioned abstracts"] --> B["Stratified train and test split"]
  B --> C["TF-IDF + logistic regression"]
  B --> D["Biomedical transformers"]
  C --> E["50-abstract held-out evaluation"]
  D --> E
```

A text classifier can help someone triage a collection of research abstracts before reading them in full. This repository measures that workflow against a small, labeled snapshot. The fixed split and baseline make the reported result reproducible.

The baseline removes blank rows and normalizes whitespace before it splits the corpus. It keeps one copy of each abstract. If identical abstracts have different labels, the command stops so you can resolve the labels.

![Inspect the saved error analysis and class-level results.](outputs/plots/error_analysis_dashboard.png)

## Workflow overview

![Abstract classifier evaluation](docs/workflow.svg)

1. Read labeled abstracts.
2. Split the records.
3. Fit the baseline.
4. Report held-out scores.

## Quick check

1. Run the baseline with the bundled data.
2. Read the held-out score.
3. Open the per-class results.
4. Check the error analysis to see where model performance differs.

**Expected result.** The baseline prints scores for the held-out records. The saved figures show results from earlier experiments.

**If the check fails.** Use the bundled data and the documented baseline command when you compare a new run with the baseline.

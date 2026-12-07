# SMS Spam Detection

I built a text classifier to identify spam messages and a small Flask application to try it on new text. The analysis compares different models, investigates the trade-off between missed spam and false alarms, and tests performance on message templates that were not seen during training.

## Data

The dataset is stored in [SMS Spam Detection/spam.csv](SMS%20Spam%20Detection/spam.csv). The `message` column contains the message and `class` identifies it as either ham (legitimate) or spam. The extra unnamed CSV columns are not used as features.

## Data provenance

The 5,572-row CSV appears to be a reformatted distribution of the SMS Spam Collection, originally published by Almeida and Gómez Hidalgo (2011). See the [UCI dataset record](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), which lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [Kaggle distribution](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) has a similarly sized CSV; the local header names differ. Local SHA-256: `62f95e12ca2d201f46805853b23375734dca006e38145b357ce23773296f7bcf`. UCI describes 5,574 messages, so the local file is not asserted to be byte-identical. Individual messages may contain personal information.

## How the analysis works

1. Read the CSV and check that the message and class columns exist.
2. Remove empty messages, unsupported labels and conflicting annotations. Match duplicates without regard to letter case or repeated whitespace, so repeated messages cannot occur on both sides of the split.
3. Reserve 25% of the cleaned data for testing, preserving the balance of legitimate and spam messages.
4. Convert text to TF-IDF features using individual words and two-word phrases. Fit the vocabulary and weights on training messages only.
5. Train a majority-class baseline, multinomial Naive Bayes and logistic regression using the same split.
6. Compare the predictions on the reserved test data and save the logistic regression pipeline as a reference model.

The majority baseline is useful because spam is commonly less frequent than legitimate messages. A classifier that predicts only the common class may appear accurate while failing to identify spam.

## Reading the results

Running the training script produces:

| Output | What it shows |
| --- | --- |
| `results/metrics.json` | Cleaning counts, split sizes, per-class precision, recall, F1, accuracy and average precision |
| `results/confusion_matrices.png` | Correct classifications, legitimate messages flagged as spam and spam messages missed |
| `results/precision_recall.png` | The trade-off between identifying more spam and avoiding false alarms |
| `results/spam_classifier.joblib` | The fitted logistic regression pipeline, including its vocabulary |

Spam precision tells us how often a spam prediction is correct. Spam recall tells us how many of the actual spam messages were detected. Both matter: missing a suspicious message is undesirable, but incorrectly hiding an important legitimate message can also cause problems.

The reference model is fixed in advance. The application uses the refined model and its training-selected threshold, described below. Its scores are not independently calibrated.

## Results on the supplied dataset

The source file contains 5,572 messages. Removing 415 normalised duplicates leaves 5,157 unique messages, with 3,867 used for training and 1,290 held out for testing. The test set includes 1,129 legitimate messages and 161 spam messages.

| Model | Accuracy | Spam recall | Spam F1 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 87.5% | 0.0% | 0.000 | 0.125 |
| Naive Bayes | 93.3% | 46.6% | 0.636 | 0.929 |
| Logistic regression | 95.1% | 60.9% | 0.757 | 0.959 |

![Held-out comparison of detected and missed spam messages](docs/spam-recall.svg)

Logistic regression identified 98 of the 161 spam messages, missing 63. Neither fitted classifier incorrectly flagged a legitimate message in this particular split. That does not mean false positives will never occur. The 60.9% spam recall also shows why a high overall accuracy can be misleading: nearly four in ten spam messages were still missed.

The [validation run](https://github.com/LeonardLeo/SMS-Spam-Detection/actions/runs/47658561561) contains the complete evaluation, confusion matrices, precision-recall chart and 5 passing automated tests.

## Run the project

Use Python 3.11 and create a virtual environment in the repository root.

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
python -m pytest -q
python train.py
python refine.py
python app.py
```

Open http://127.0.0.1:5000 in your browser. Enter a text message and select **Check message**. The page displays the predicted class and spam score and decision threshold. The application loads the trained pipeline once when it starts and does not save submitted messages.

To train on another CSV with the same column names:

```bash
python train.py --data path/to/messages.csv --output results
```

## Project structure

```text
train.py                      Data preparation, modelling and evaluation
refine.py                     Recall-oriented modelling
predict.py                    Local command-line classification
app.py                        Flask application
templates/index.html          Prediction interface
tests/                        Data, model and application checks
requirements.txt              Python dependencies
SMS Spam Detection/           Original dataset and project implementation
.github/workflows/             Automated validation
```

## Recall-oriented experiment: measured results

Class-weighted logistic regression with combined word and character features achieved the highest training out-of-fold F2 score (95.60%). The threshold selected from those training scores was 0.4220.

| Measure | Refined classifier |
| --- | ---: |
| Accuracy | 98.53% |
| Spam precision | 93.29% |
| Spam recall | 95.03% |
| Spam F1 | 94.15% |
| Average precision | 0.9778 |

| Prediction outcome | Initial logistic regression | Refined classifier |
| --- | ---: | ---: |
| Spam detected | 98 | 153 |
| Spam missed | 63 | 8 |
| Legitimate messages flagged | 0 | 11 |
| Legitimate messages correctly retained | 1129 | 1118 |

![Detection errors before and after recall-oriented modelling](docs/refined-comparison.svg)

The increase in recall comes with false alarms. The appropriate threshold depends on the relative costs of missing spam and incorrectly blocking legitimate messages.

The previous test partition is reused for this exploratory comparison; it is not a fresh external validation set. The [recorded validation run](https://github.com/LeonardLeo/SMS-Spam-Detection/actions/runs/47664080342) passed 7 automated tests and executed both modelling scripts. See the [experiment methodology](docs/recall-experiment.md) for the training-only selection procedure.

## Classify a new message locally

After running `python refine.py`, run `python predict.py` and type or paste a message. The command uses the refined model bundle and its stored threshold, rather than the classifier's default decision rule. Input is processed locally; only the label, score and threshold are printed. The score is not a calibrated probability. Load only trusted model bundles.

## End-to-end validation

After training, `python validate_inference.py` reloads the saved refined model and verifies that the predicted class uses its stored threshold. It also submits sample messages through the actual Flask application and checks that the rendered result agrees with the loaded model. The automated workflow records this check in `results/inference_validation.json` and captures the installed dependencies in `results/environment.txt`. This verifies integration, not new predictive accuracy.

## Testing unfamiliar message templates

Removing exact duplicates does not prevent nearly identical messages from being divided between training and testing. For this experiment, URLs, email addresses and numbers are replaced with placeholders, and messages with at least 0.90 character n-gram cosine similarity are connected into groups. The group definition is fixed before modelling and does not use labels.

The same word-and-character logistic regression is evaluated on a random split and a template-group split. Each threshold is chosen using out-of-fold predictions from its own training partition. Grouped validation also keeps templates together within the training folds.

```bash
python template_evaluation.py
```

The report `results/template_metrics.json` counts overlapping groups in the random split and records precision, recall, average precision and classification errors for both experiments. The accompanying `results/template_precision_recall.svg` shows the two precision-recall curves and their respective prevalence baselines. The [automated analysis](https://github.com/LeonardLeo/SMS-Spam-Detection/actions) makes both available as aggregate artifacts.

Similar text is only a proxy for shared campaigns; this is not chronological or external validation. The two splits also contain different messages, so differences in performance cannot be attributed solely to template overlap.

## Limitations

The test set measures performance on messages drawn from the supplied dataset, rather than new campaigns or a later time period. Case-insensitive duplicate checks do not guarantee removal of near-duplicates. New slang, unusual spellings and changes in spam tactics may reduce accuracy. The local application is a demonstration, not a substitute for a production spam filter or a security assessment.

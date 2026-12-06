# Recall-oriented modelling experiment

The initial classifiers were evaluated on a fixed 25% test partition. Accuracy masked the number of spam messages missed, particularly for SMS. This follow-up compares class-weighted logistic regression using word features and a combination of word and character features.

Three-fold stratified cross-validation is performed on the original training partition. For each candidate the out-of-fold scores determine a decision threshold that maximises F2, which gives recall more weight than precision. The chosen feature configuration and threshold are fixed before fitting the final model on the entire training partition.

The original test partition is reused for comparison. Since its initial results were already known when this experiment was designed, the new results are exploratory rather than an independent final assessment. A new, time-separated dataset would be necessary to assess generalisation to future spam campaigns.

Run:

```bash
python refine.py
```

The output includes the cross-validation choices, threshold, dataset hash, scikit-learn version, evaluation metrics and confusion matrix. The model bundle stores the fitted pipeline and its decision threshold. The original model and results are kept for comparison.

The score returned by the classifier is not a calibrated probability. The F2 objective is a modelling choice, not an estimate of the real-world cost of missing or blocking a message.

## Recorded experiment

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


# BTS ARIRANG Multi-Model Evaluation Report

Best baseline model on the packaged challenge holdout: **naive_bayes**

## Evaluation protocol

The baseline models are trained on the packaged seed dataset and evaluated on `data/labeled/challenge_holdout.csv`, which contains harder, more mixed-sentiment examples so the metrics are more realistic than a near-duplicate random split.

## Comparison table

```text
 accuracy  macro_f1  weighted_f1  macro_precision  macro_recall  n_samples  model_name  evaluation_split
   0.7315    0.7299       0.7299           0.7296        0.7315        108 naive_bayes challenge_holdout
   0.7222    0.7213       0.7213           0.7217        0.7222        108         svm challenge_holdout
   0.7130    0.7150       0.7150           0.7356        0.7130        108      logreg challenge_holdout
```

## Notes

- `logreg`, `naive_bayes`, and `svm` are trained and saved inside `models/`.
- DistilBERT code is included separately and can be trained with `python run_training.py --train-distilbert`.
- The challenge holdout is intentionally tougher and includes more mixed / less templated phrasing.
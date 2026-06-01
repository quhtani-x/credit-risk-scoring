# Credit Risk Scoring

Predicts whether a loan applicant will default, using logistic regression — the
same kind of model banks use for credit scoring. Features are income, loan
amount, credit-history length, and existing debt. It reports accuracy + AUC and
scores example applicants, plus plots the ROC curve.

Trains on synthetic-but-realistic applicant data so it runs with no dataset.

## what it shows

- logistic regression trained on 2000 applicants
- precision / recall report + AUC score
- probability-of-default for a "safe" vs a "risky" applicant
- ROC curve plot

## run

```bash
pip install scikit-learn numpy matplotlib
python score.py
```

example:

```
example scores (chance of default):
  safe applicant     4.2%
  risky applicant   91.7%
```

tags: ai, ml, finance, credit-scoring, scikit-learn

probability of default is exactly what a bank wants before lending money.

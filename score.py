import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
# DISCLAIMER , some  comments has been added by Ai as my code didnt have much comments and i told the Ai to explain the code , also remove dead commented code

# predicts whether a loan applicant will default, using logistic regression.
# features: income, loan amount, credit history length, existing debt.
# it trains on synthetic-but-realistic applicants, reports accuracy + AUC, then
# scores a couple of example people. also plots the ROC curve.
# pip install scikit-learn numpy matplotlib

rng = np.random.default_rng(0)


def make_data(n=2000):
    income = rng.normal(50, 20, n).clip(10, None)        # k$/year
    loan = rng.normal(20, 10, n).clip(1, None)           # k$
    history = rng.normal(8, 4, n).clip(0, None)          # years
    debt = rng.normal(10, 8, n).clip(0, None)            # k$ existing debt

    # "true" risk: low income, big loan, short history, high debt -> more likely to default
    risk = (loan / income) * 2 + (debt / income) * 1.5 - history * 0.1
    prob = 1 / (1 + np.exp(-(risk - 1.5)))
    default = (rng.random(n) < prob).astype(int)

    X = np.column_stack([income, loan, history, debt])
    return X, default


def main():
    X, y = make_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)

    model = LogisticRegression(max_iter=1000)
    model.fit(Xtr, ytr)

    pred = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]
    print(classification_report(yte, pred))
    print(f"AUC: {roc_auc_score(yte, proba):.3f}")

    # score a couple of example applicants
    people = {
        "safe applicant":  [80, 10, 12, 2],   # high income, small loan
        "risky applicant": [25, 40, 1, 30],   # low income, huge loan, lots of debt
    }
    print("\nexample scores (chance of default):")
    for name, feats in people.items():
        p = model.predict_proba([feats])[0][1]
        print(f"  {name:<16} {p*100:5.1f}%")

    # ---- ROC curve ----
    import matplotlib.pyplot as plt
    fpr, tpr, _ = roc_curve(yte, proba)
    plt.plot(fpr, tpr, label=f"model (AUC {roc_auc_score(yte, proba):.2f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="random guess")
    plt.xlabel("false positive rate")
    plt.ylabel("true positive rate")
    plt.title("credit risk model - ROC curve")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()

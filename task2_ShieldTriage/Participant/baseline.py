#!/usr/bin/env python3
"""
baseline.py -- ShieldTriage TF-IDF + tabular baseline with GroupKFold CV.

Run after generate_data.py:   python baseline.py
Writes submission.csv (probabilities thresholded with OOF-tuned cut-offs).
"""
import os
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("SHIELD_OUT", HERE)
LABELS = ["active_account_takeover", "social_engineering_phish", "unauthorized_payment",
          "merchant_chargeback_dispute", "self_inflicted_auth_lockout"]
SEED = 42


def build_model():
    text = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=150_000)),
    ])
    log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    pre = ColumnTransformer([
        ("text", text, "message_text"),
        ("num", Pipeline([("log", log1p), ("sc", StandardScaler())]), ["account_age_days", "prior_tickets"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["channel"]),
    ])
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=2000, solver="liblinear"), n_jobs=-1)
    return Pipeline([("pre", pre), ("clf", clf)])


def tune_thresholds(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    best = []
    for j in range(y.shape[1]):
        scores = [f1_score(y[:, j], (p[:, j] >= t).astype(int), zero_division=0) for t in grid]
        best.append(grid[int(np.argmax(scores))])
    return np.array(best)


def main():
    train = pd.read_csv(os.path.join(DATA, "train.csv"))
    test = pd.read_csv(os.path.join(DATA, "test.csv"))
    X, y, groups = train.drop(columns=LABELS), train[LABELS].values, train["group_id"].values
    X = X.drop(columns=["group_id"])

    oof = np.zeros(y.shape)
    for k, (tr, va) in enumerate(GroupKFold(n_splits=5).split(X, y, groups)):
        m = build_model().fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])
        print(f"fold {k}: macro-F1@0.5 = {f1_score(y[va], (oof[va] >= 0.5).astype(int), average='macro', zero_division=0):.4f}")

    thr = tune_thresholds(y, oof)
    f_def = f1_score(y, (oof >= 0.5).astype(int), average="macro", zero_division=0)
    f_tun = f1_score(y, (oof >= thr).astype(int), average="macro", zero_division=0)

    print("\nPer-class report (OOF):")
    rows = []
    for j, name in enumerate(LABELS):
        rows.append(dict(label=name, prevalence=y[:, j].mean(), thr=thr[j],
                         f1_at_0_5=f1_score(y[:, j], (oof[:, j] >= 0.5).astype(int), zero_division=0),
                         f1_tuned=f1_score(y[:, j], (oof[:, j] >= thr[j]).astype(int), zero_division=0)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"\nOOF Macro F1 @ 0.5 threshold : {f_def:.4f}")
    print(f"OOF Macro F1 tuned thresholds: {f_tun:.4f}")
    if 0.55 <= f_tun <= 0.68:
        print("Sanity check PASSED: baseline is inside the expected 0.55-0.68 band (non-trivial, leak-free, improvable).")
    else:
        print("Sanity check WARNING: tuned OOF Macro F1 is outside 0.55-0.68; revisit generator difficulty knobs.")

    final = build_model().fit(X, y)
    p_test = final.predict_proba(test)
    sub = pd.DataFrame({"ticket_id": test["ticket_id"]})
    for j, name in enumerate(LABELS):
        sub[name] = (p_test[:, j] >= thr[j]).astype(int)
    sub.to_csv(os.path.join(DATA, "submission.csv"), index=False)
    print(f"\nWrote submission.csv ({len(sub)} rows)")

    lab_path = os.path.join(DATA, "test_labels.csv")
    if os.path.exists(lab_path):   # organizer-side check only; participants will not have this file
        truth = pd.read_csv(lab_path).set_index("ticket_id").loc[sub["ticket_id"], LABELS].values
        print(f"[organizer check] held-out test Macro F1: {f1_score(truth, sub[LABELS].values, average='macro', zero_division=0):.4f}")


if __name__ == "__main__":
    main()

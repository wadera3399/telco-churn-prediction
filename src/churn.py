"""Customer churn prediction: data cleaning, model comparison, evaluation.

Usage:
    python src/churn.py                       # train, evaluate, write reports/
    python src/churn.py --data path/to.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score, confusion_matrix, precision_recall_curve,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Churn"
RANDOM_STATE = 42

# Business assumptions used to choose a decision threshold (change them freely).
COST_MISSED_CHURNER = 500   # revenue lost when a churner is not contacted
COST_RETENTION_OFFER = 50   # cost of a retention offer sent to one customer


def load_and_clean(path: Path) -> pd.DataFrame:
    """Load the raw CSV and fix the data quality problems found in it."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    if "customerID" in df.columns:
        df = df.drop_duplicates(subset="customerID")   # same customer listed twice
        df = df.drop(columns=["customerID"])

    # TotalCharges has blank strings for customers with tenure 0 (new customers).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype("string").str.strip(), errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    df = df.reset_index(drop=True)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna(df["SeniorCitizen"])
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)
    return df


def split_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame, scale: bool) -> ColumnTransformer:
    numeric, categorical = split_columns(X)
    return ColumnTransformer(
        [
            ("num", StandardScaler() if scale else "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def candidate_models(X: pd.DataFrame) -> dict[str, Pipeline]:
    return {
        "Logistic regression": Pipeline([
            ("prep", build_preprocessor(X, scale=True)),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "Random forest": Pipeline([
            ("prep", build_preprocessor(X, scale=False)),
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                             class_weight="balanced", n_jobs=-1,
                                             random_state=RANDOM_STATE)),
        ]),
        "Gradient boosting": Pipeline([
            ("prep", build_preprocessor(X, scale=False)),
            ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200,
                                                     max_depth=4, random_state=RANDOM_STATE)),
        ]),
    }


def best_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, float]:
    """Threshold with the lowest total business cost, and that cost per customer."""
    best_t, best_cost = 0.5, np.inf
    for t in np.linspace(0.05, 0.95, 91):
        pred = proba >= t
        fn = int(((~pred) & (y_true == 1)).sum())
        contacted = int(pred.sum())
        cost = fn * COST_MISSED_CHURNER + contacted * COST_RETENTION_OFFER
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    return best_t, best_cost / len(y_true)


def cost_per_customer(y_true, proba, threshold) -> float:
    pred = proba >= threshold
    fn = int(((~pred) & (y_true == 1)).sum())
    return (fn * COST_MISSED_CHURNER + int(pred.sum()) * COST_RETENTION_OFFER) / len(y_true)


def run(data_path: Path, out_dir: Path, model_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_clean(data_path)
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # 1. Compare models with 5-fold cross-validation on the training set only.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = candidate_models(X_train)
    cv_scores = {}
    for name, pipe in models.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_scores[name] = {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}
    best_name = max(cv_scores, key=lambda n: cv_scores[n]["mean"])

    # 2. Choose the threshold on training data (out-of-fold style: fit, then use CV predictions).
    from sklearn.model_selection import cross_val_predict
    best = models[best_name]
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, _ = best_threshold(y_train.to_numpy(), oof)

    # 3. Fit on all training data and evaluate once on the untouched test set.
    best.fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    y_arr = y_test.to_numpy()
    pred = proba >= threshold
    tn, fp, fn, tp = confusion_matrix(y_arr, pred).ravel()

    baseline_cost = cost_per_customer(y_arr, np.zeros(len(y_arr)), 1.0)   # contact nobody
    contact_all_cost = cost_per_customer(y_arr, np.ones(len(y_arr)), 0.0)  # contact everybody
    model_cost = cost_per_customer(y_arr, proba, threshold)

    metrics = {
        "rows": int(len(df)),
        "churn_rate": round(float(y.mean()), 4),
        "cv_roc_auc": cv_scores,
        "best_model": best_name,
        "test_roc_auc": round(float(roc_auc_score(y_arr, proba)), 4),
        "test_pr_auc": round(float(average_precision_score(y_arr, proba)), 4),
        "threshold": round(threshold, 2),
        "precision": round(float(tp / (tp + fp)), 4) if tp + fp else 0.0,
        "recall": round(float(tp / (tp + fn)), 4) if tp + fn else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "cost_per_customer": {
            "contact_nobody": round(baseline_cost, 2),
            "contact_everybody": round(contact_all_cost, 2),
            "model": round(model_cost, 2),
        },
        "assumptions": {"cost_missed_churner": COST_MISSED_CHURNER,
                        "cost_retention_offer": COST_RETENTION_OFFER},
    }

    # 4. Explain the model with permutation importance on the test set.
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                 random_state=RANDOM_STATE, n_jobs=-1)
    importance = (pd.Series(imp.importances_mean, index=X_test.columns)
                  .sort_values(ascending=False).head(10))
    metrics["top_features"] = {k: round(float(v), 4) for k, v in importance.items()}

    draw_charts(y_arr, proba, importance, threshold, out_dir)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(best, model_dir / "churn_model.joblib")
    return metrics


def draw_charts(y, proba, importance, threshold, out_dir: Path) -> None:
    fpr, tpr, _ = roc_curve(y, proba)
    prec, rec, _ = precision_recall_curve(y, proba)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr, color="#1f4e79", linewidth=2)
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(title=f"ROC curve (AUC {roc_auc_score(y, proba):.3f})",
                xlabel="False positive rate", ylabel="True positive rate")
    axes[1].plot(rec, prec, color="#c0392b", linewidth=2)
    axes[1].set(title=f"Precision-recall (AP {average_precision_score(y, proba):.3f})",
                xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    importance.sort_values().plot.barh(ax=ax, color="#1f4e79")
    ax.set(title="Top 10 features (permutation importance, drop in ROC-AUC)", xlabel="Importance")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Customer churn prediction")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "telco_customer_churn.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "reports")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    args = parser.parse_args(argv)
    metrics = run(args.data, args.out, args.models)
    print(json.dumps({k: metrics[k] for k in
                      ("rows", "churn_rate", "best_model", "test_roc_auc", "test_pr_auc",
                       "threshold", "precision", "recall", "cost_per_customer")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

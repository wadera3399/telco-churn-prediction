import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import churn  # noqa: E402


def make_raw(n=400, seed=0):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.6, 0.2, 0.2])
    monthly = rng.uniform(20, 110, n).round(2)
    # churn is more likely for short tenure and month-to-month contracts
    p = 0.1 + 0.4 * (contract == "Month-to-month") + 0.3 * (tenure < 12)
    churned = rng.random(n) < np.clip(p, 0, 0.9)
    return pd.DataFrame({
        "customerID": [f"C{i}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "tenure": tenure,
        "Contract": contract,
        "MonthlyCharges": monthly,
        "TotalCharges": (tenure * monthly).round(2).astype(str),
        "Churn": np.where(churned, "Yes", "No"),
    })


def test_cleaning_fixes_known_problems(tmp_path):
    raw = make_raw(50)
    raw.loc[0, "TotalCharges"] = " "                       # blank string, as in the real file
    raw = pd.concat([raw, raw.iloc[[1]]])                  # same customer twice
    path = tmp_path / "raw.csv"
    raw.to_csv(path, index=False)

    df = churn.load_and_clean(path)
    assert len(df) == 50                                   # duplicate customer removed
    assert "customerID" not in df.columns
    assert df["TotalCharges"].dtype.kind == "f"
    assert df.loc[0, "TotalCharges"] == 0.0                # blank became 0
    assert set(df["Churn"].unique()) <= {0, 1}
    assert set(df["SeniorCitizen"].unique()) <= {"Yes", "No"}


def test_best_threshold_matches_cost_ratio():
    # With costs 500 (missed) and 50 (offer), contacting anyone with P(churn) > 1/11 pays off.
    rng = np.random.default_rng(1)
    proba = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < proba).astype(int)   # perfectly calibrated
    t, _ = churn.best_threshold(y, proba)
    assert t == pytest.approx(50 / 550, abs=0.04)


def test_cost_baselines():
    y = np.array([1, 0, 0, 0])
    assert churn.cost_per_customer(y, np.zeros(4), 1.0) == churn.COST_MISSED_CHURNER / 4
    assert churn.cost_per_customer(y, np.ones(4), 0.0) == churn.COST_RETENTION_OFFER


def test_full_run_writes_outputs_and_beats_chance(tmp_path):
    raw = tmp_path / "raw.csv"
    make_raw(600).to_csv(raw, index=False)
    metrics = churn.run(raw, tmp_path / "reports", tmp_path / "models")

    assert metrics["test_roc_auc"] > 0.65                  # signal was planted in the data
    assert metrics["cost_per_customer"]["model"] < metrics["cost_per_customer"]["contact_nobody"]
    cm = metrics["confusion_matrix"]
    assert sum(cm.values()) == 120                         # 20% of 600 held out
    for name in ["metrics.json", "roc_pr_curves.png", "feature_importance.png"]:
        assert (tmp_path / "reports" / name).exists()
    assert (tmp_path / "models" / "churn_model.joblib").exists()
    assert json.loads((tmp_path / "reports" / "metrics.json").read_text())["best_model"]

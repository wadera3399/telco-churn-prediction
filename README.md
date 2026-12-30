# Customer Churn Prediction (Telecom)

![tests](https://github.com/wadera3399/telco-churn-prediction/actions/workflows/tests.yml/badge.svg)

A machine learning project that predicts which telecom customers will cancel their service, and turns the predictions into a **retention decision with a business cost**.
Churn prediction is one of the most common data science problems at Canadian telecoms, banks and subscription businesses.

![Project infographic](reports/infographic.png)

## Business problem

Losing a customer costs far more than a retention offer. The goal is to find the customers worth contacting, not just to maximise an accuracy score.

## Data

IBM Telco Customer Churn sample dataset: 7,043 customers, 20 features (contract, tenure, services, billing), 26.5% churned.
The file is included in `data/` (public sample data, not real customer records).

## Method

1. **Cleaning:** blank `TotalCharges` values (new customers with tenure 0) set to 0, duplicate customer IDs removed, target and `SeniorCitizen` made consistent.
2. **Modelling:** a scikit-learn `Pipeline` (scaling and one-hot encoding inside the pipeline, so nothing leaks from the test set) compared with 5-fold stratified cross-validation:
   logistic regression, random forest and gradient boosting.
3. **Honest evaluation:** an 80/20 stratified split. The test set is used once, after the model and the threshold are chosen on training data only.
4. **Business threshold:** the decision threshold is chosen to minimise cost, not fixed at 0.5.
5. **Explainability:** permutation importance on the test set.

## Results (test set, 1,409 customers)

| Model | Cross-validated ROC-AUC |
|---|---|
| Logistic regression | 0.846 ± 0.012 |
| Random forest | 0.845 ± 0.009 |
| Gradient boosting | 0.847 ± 0.010 |

The three models are statistically indistinguishable, so a simple logistic regression would be a reasonable production choice because it is easier to explain.
The pipeline picks gradient boosting by the highest mean score.

**Test performance (gradient boosting):** ROC-AUC **0.842**, PR-AUC **0.659**.

![ROC and precision-recall curves](reports/roc_pr_curves.png)

### What drives churn

![Feature importance](reports/feature_importance.png)

- **Contract type is the strongest signal.** Churn is 42.7% on month-to-month contracts, 11.3% on one-year and 2.8% on two-year.
- **Tenure is second.** Customers in their first 12 months churn at 47.4%, falling to 9.5% after four years.
- Internet service type, online security and tech support come next.

### Business impact

Assumptions (editable at the top of `src/churn.py`): a missed churner costs **$500** in lost revenue, a retention offer costs **$50**.

| Strategy | Cost per customer |
|---|---|
| Contact nobody | $132.72 |
| Contact everybody | $50.00 |
| **Model-based targeting** | **$39.78** |

The model cuts cost per customer by about **20% versus contacting everyone** and **70% versus doing nothing**.
With these costs the best threshold is low (0.07), so the model catches 95% of churners (recall) but only 38% of the customers contacted actually churn (precision).
That is the right trade-off when a missed churner costs ten times an offer. With different costs the threshold, and the savings, change.

## Limitations

- Sample data from one company; results will differ on real customer data.
- The cost figures are assumptions, not measured values.
- No time dimension: the data is a single snapshot, so the model cannot be tested on future months.
- Offers are assumed to work. A real project would run an A/B test to measure whether contacting a predicted churner really prevents the churn.

## How to run

```bash
git clone https://github.com/wadera3399/telco-churn-prediction.git
cd telco-churn-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/churn.py              # trains, evaluates and writes reports/ and models/
python src/make_infographic.py   # rebuilds reports/infographic.png from the results
pytest                  # 4 tests
```

Outputs: `reports/metrics.json`, `reports/infographic.png`, `reports/roc_pr_curves.png`, `reports/feature_importance.png`, `models/churn_model.joblib`.

## Tools

Python · pandas · scikit-learn (Pipeline, cross-validation, permutation importance) · matplotlib · pytest · GitHub Actions

## Author

Mohsin Javed - [LinkedIn](https://www.linkedin.com/in/mohsin-javed-aaa806150)

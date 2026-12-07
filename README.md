# Production-Ready-Credit-Risk-ML-System

![Python](https://img.shields.io/badge/Python-3.12-0A7BBB)
![Model](https://img.shields.io/badge/Model-XGBoost-E07A2F)
![API](https://img.shields.io/badge/API-FastAPI-009688)
![Explainability](https://img.shields.io/badge/Explainability-SHAP-8E44AD)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)
![Tests](https://img.shields.io/badge/Tests-14%20passing-2E9E5B)
[![Live demo](https://img.shields.io/badge/Live%20demo-Render-46E3B7)](https://credit-risk-system-tbqv.onrender.com)

An end-to-end credit risk system: it estimates the probability that a loan applicant will default, recommends **approve** or **decline**, and explains the decision. It covers data cleaning, model comparison, probability calibration, a profit-based approval threshold, SHAP explanations, a FastAPI service, a web interface, automated tests, Docker and deployment.

**Live demo:** https://credit-risk-system-tbqv.onrender.com
(Hosted on a free plan: after a quiet period the first load can take about a minute while the app wakes up.)

![Web interface](reports/ui_screenshot.png)

## What it does

- Takes ten applicant and loan details (two are optional) and returns a **calibrated default probability**.
- Recommends approve or decline using a threshold chosen to **maximise expected profit**, not the default 0.5 cutoff.
- Shows the **six factors** that pushed the applicant's risk up or down, using SHAP values.
- Exposes everything through a documented REST API (`/docs`).

## Results

Data: public Credit Risk Dataset, about 32.4k loans after cleaning, with a 21.9% default rate. Split 60% train, 20% validation, 20% test.

**Model comparison (validation set)**

| Model | ROC-AUC | PR-AUC | Brier score | Log loss |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.872 | 0.729 | 0.1005 | 0.3371 |
| XGBoost | **0.950** | **0.909** | **0.0507** | **0.1869** |

Lower is better for Brier score and log loss. A random guess would score a PR-AUC of 0.22.

**Final, untouched test set**

- ROC-AUC: **0.946**
- Brier score: 0.0553 before calibration, 0.0549 after

**Calibration check (test set):** predicted vs actual default rate by risk group.

| Predicted risk | Loans | Predicted | Actual |
|---|---|---|---|
| 0 to 5% | 3,274 | 1.8% | 2.0% |
| 5 to 10% | 900 | 7.2% | 7.7% |
| 10 to 20% | 750 | 14.9% | 17.7% |
| 20 to 40% | 468 | 24.7% | 25.6% |
| 40 to 70% | 99 | 54.4% | 48.5% |
| 70 to 100% | 992 | 99.0% | 99.1% |

**Business result (test set, illustrative costs)**

| Strategy | Approved | Net profit |
|---|---|---|
| Approve everyone | 100% | -$4.45M |
| Threshold 0.50 | 84.1% | +$2.54M |
| **Profit-optimised threshold (0.14)** | **71.2%** | **+$3.07M** |

Choosing the threshold from costs earns about 20% more than the default 0.5 cutoff, while approving fewer loans. The costs are assumptions: a defaulted loan loses 60% of its amount, and a repaid loan earns 10%. With those numbers the theoretical threshold is 0.10 / (0.10 + 0.60) = 0.143, and the search over the validation set found 0.14.

## How it works

```mermaid
flowchart LR
    A[Credit risk dataset] --> B[Cleaning and EDA]
    B --> C[Train XGBoost<br/>60/20/20 split]
    C --> D[Isotonic calibration<br/>validation set]
    D --> E[Profit-based threshold<br/>validation set]
    E --> F[(credit_model.joblib)]
    F --> G[FastAPI<br/>/predict /options /health]
    G --> H[Web interface]
    G --> I[Docker image on Render]
```

Design decisions:

- **Native handling of categories and missing values.** XGBoost reads the text columns and missing values directly, so there is no separate preprocessing pipeline to keep in sync between training and serving. The allowed categories are fixed in one place (`src/common.py`).
- **Calibration.** Probabilities are corrected with isotonic regression fitted on the validation set, then checked on the test set. A lender needs the number itself to be honest, not just the ranking.
- **Threshold from costs.** Approve when the default probability is below the threshold that maximises expected profit. This only works well because the probabilities are calibrated.
- **Explanations.** SHAP values come from XGBoost's built-in exact tree computation, so the live app needs no extra library.
- **Validation.** The API rejects impossible input (for example age 5 or an unknown loan grade) with a clear error.

## Charts

| Model comparison | What drives predictions |
|---|---|
| ![ROC curves](reports/model_comparison.png) | ![SHAP importance](reports/shap_importance.png) |

| One applicant explained | Exploratory analysis |
|---|---|
| ![Single explanation](reports/shap_one_applicant.png) | ![EDA](reports/eda_overview.png) |

Top drivers by average impact: loan grade, loan as a share of income, annual income, home ownership and loan purpose.

## API

`POST /predict` with an applicant:

```json
{
  "person_age": 35,
  "person_income": 90000,
  "person_home_ownership": "MORTGAGE",
  "person_emp_length": 8,
  "loan_intent": "HOMEIMPROVEMENT",
  "loan_grade": "A",
  "loan_amnt": 8000,
  "loan_int_rate": 7.5,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 10
}
```

Example response (shortened, values illustrative):

```json
{
  "default_probability": 0.005,
  "risk_level": "Low",
  "decision": "APPROVE",
  "threshold": 0.14,
  "expected_profit_if_approved": 780.0,
  "reasons": [
    {"label": "Annual income", "value": 90000, "impact": -1.4, "direction": "lowers risk"},
    {"label": "Loan grade", "value": "A", "impact": -0.7, "direction": "lowers risk"}
  ]
}
```

Other endpoints: `GET /options` (dropdown choices and threshold), `GET /health`, and interactive docs at `/docs`.

## Run it locally

```bash
git clone https://github.com/sonujose123/Production-Ready-Credit-Risk-ML-System.git
cd Production-Ready-Credit-Risk-ML-System
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload          # open http://127.0.0.1:8000
```

Retrain the model: run `notebooks/01_eda_cleaning.ipynb` to create the cleaned data file, then:

```bash
python -m src.train              # train, calibrate, choose threshold, final test report
python -m src.compare_models     # logistic regression vs XGBoost
python -m src.explain_report     # SHAP charts
python -m pytest -q              # 14 tests
```

With Docker:

```bash
docker build -t credit-risk-app .
docker run -p 8000:8000 credit-risk-app
```

## Project structure

```
app/            FastAPI service (main.py) and web interface (static/index.html)
src/            common.py, train.py, compare_models.py, explain_report.py
tests/          API and data-preparation tests
notebooks/      Exploration and cleaning
models/         Saved model, calibrator and threshold
reports/        Charts used in this README
Dockerfile      Container recipe used for deployment
```

## Limitations

- **Approved loans only.** The dataset contains only loans that were already approved, so the model cannot learn how rejected applicants would have behaved (selection bias).
- **Illustrative costs.** The 60% loss and 10% profit figures are assumptions. A real lender would use its own, and the best threshold would change with them.
- **Lender-assigned inputs.** Loan grade and interest rate come from the lender's own risk assessment. In an earlier experiment, removing both lowered ROC-AUC from about 0.95 to 0.90, so the model leans on them. It suits a stage of the process where they are already known.
- **Mild optimism.** The calibrator and the threshold were both tuned on the same validation set. Both have very few parameters, and the test set was used only for the final report, but the effect is not zero.
- **No fairness audit.** Inputs such as age and home ownership were not checked for biased outcomes across groups. This system must not be used for real lending decisions.
- **No monitoring.** There is no drift detection or retraining schedule, which a production system would need.
- **Free hosting.** The demo sleeps when idle, so the first request can be slow.

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP values, FastAPI, Pydantic, pytest, Docker, Render. The interface is plain HTML, CSS and JavaScript.

## Author

Built by Sonu Jose.

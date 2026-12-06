# Loan Default Risk Model

A credit-risk scoring model that ranks loan/credit-card applicants by probability of default (PD) and converts the score into a decision threshold justified by expected loss. The core question is not "is the model accurate?" but "does it rank risk better than a simple credit rule, and where should we decline/review?"

---

## Problem

**Question.** Can a model rank applicants by default risk better than a simple credit rule?

**Decision use.** Score applicants at application time, rank by PD, and flag/decline those above a PD threshold chosen to minimise expected loss (loss on bad approvals + profit forgone on good declines).

## Data

- **Source:** UCI / Kaggle "Default of Credit Card Clients" (Taiwan, 2005; 30,000 card holders). File: `data/raw/default_of_credit_card_clients.xls`.
- **Target:** `default payment next month` (1 = default). **Default rate: 22.12%** (6,636 / 30,000) — moderately imbalanced.
- **Features (application/account-state, pre-outcome):**
  - Credit/identity: `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`.
  - Repayment status (months t to t-5): `PAY_0, PAY_2..PAY_6` (delinquency severity; -1/0 = paid/duly, >=1 = months delayed).
  - Bill amounts & payments (6 months): `BILL_AMT1..6`, `PAY_AMT1..6`.
- **Dropped:** `ID` (identifier). No post-default / leakage fields present.
- **Cleaning:** undocumented `EDUCATION` codes {0,5,6} -> "other/unknown" (4); `MARRIAGE` {0} -> other (3). Missing engineered ratios (e.g. zero-bill pay/bill ratio) median-imputed inside the pipeline.

## Feature engineering

Engineered from the raw bill/payment history (all observable at scoring time):

| Feature | Rationale |
|---|---|
| `utilization_1`, `avg_utilization` | balance / limit pressure |
| `pay_to_bill_ratio_1` | repayment capacity vs balance |
| `avg_pay_amt`, `avg_bill_amt` | level of activity |
| `bill_trend`, `pay_trend` | 6-month direction (deterioration) |
| `max_delinquency`, `months_delinquent`, `recent_delinquent` (`PAY_0>0`) | delinquency severity/recency |
| `pay_status_mean` | average delinquency state |
| `credit_headroom` | remaining limit |

## Modelling

- **Split:** stratified 75/25 train/test (22,500 / 7,500), `random_state=42`, preserving 22.1% default rate.
- **Models (same holdout):**
  - *Simple credit rule (baseline)* — flags if recently delinquent (`PAY_0>=1`) OR severe delinquency (`max_delinquency>=2`) OR high utilisation (`BILL_AMT1/LIMIT_BAL>0.9`). Used as the "simple rule" benchmark.
  - *Logistic Regression* — balanced class weights, median impute + standardise + one-hot; interpretable linear baseline.
  - *LightGBM* — gradient-boosted trees (`n_estimators=400, lr=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8`), balanced class weights; captures non-linear delinquency/utilisation interactions.
- **Primary metric:** PR-AUC (average precision) — appropriate under class imbalance. Also report ROC-AUC and Brier score.
- **Validation note:** no application-vintage timestamp exists in this source, so a true out-of-time / walk-forward split is not possible; a stratified random split is used (see Watch-outs).

## Results (holdout, n=7,500)

| Model | ROC-AUC | PR-AUC (AP) | Brier | Precision @0.50 | Recall @0.50 |
|---|---:|---:|---:|---:|---:|
| Simple credit rule (baseline) | 0.723 | 0.420 | 0.174 | 0.477 | 0.518 |
| Logistic Regression | 0.753 | 0.496 | 0.194 | 0.445 | 0.602 |
| **LightGBM (selected)** | **0.773** | **0.550** | **0.170** | 0.466 | 0.611 |

**LightGBM ranks defaulters materially better than the simple rule** (+0.13 PR-AUC, +0.05 ROC-AUC; lower Brier). The PR baseline is the default rate (~0.22); LightGBM lifts average precision to 0.55. Logistic regression sits in between, confirming non-linear effects add value.

![ROC and PR curves](reports/figures/roc_pr_curves.png)

### Decile lift (ranking quality)

LightGBM concentrates defaults into the top deciles far more sharply than the rule:

| Decile (1 = highest risk) | Applicants | Avg PD | Actual default rate | Lift | Cumulative default capture |
|---:|---:|---:|---:|---:|---:|
| 1 | 750 | 0.89 | 69.5% | 3.14x | 31.4% |
| 2 | 750 | 0.71 | 41.5% | 1.87x | 50.2% |
| 3 | 750 | 0.55 | 26.4% | 1.19x | 62.1% |
| 4 | 750 | 0.43 | 19.5% | 0.88x | 70.9% |
| 5 | 750 | 0.35 | 17.3% | 0.78x | 78.7% |
| 10 (lowest) | 750 | 0.06 | 5.9% | 0.27x | 100% |

Top decile defaults at 69.5% (3.14x portfolio average) and captures 31% of all defaulters in 10% of applicants; the top 3 deciles capture 62%. The simple rule flattens this separation (see plot).

![Decile lift](reports/figures/decile_lift.png)

## Threshold & expected-loss justification

Thresholds are set by **expected loss**, not an arbitrary 0.5 cutoff.

**Decision rule.** Decline/review an applicant if `PD >= t`. Approve otherwise.
**Expected loss (test set) at threshold t:**
`Total = (LGD * EAD of bad approved) + (MARGIN * EAD of good declined) + review_cost * flagged`

**Scenario assumptions (transparent, NTD '000s):** `LGD = 60%`, net `MARGIN = 18%` of EAD on a good account, `EAD` proxy = current bill (`BILL_AMT1`, capped >=0), review friction = 0. This implies a **break-even PD = MARGIN / (MARGIN + LGD) = 23.1%** (approve when expected margin exceeds expected loss).

| Policy (test, n=7,500; 1,659 defaults) | Threshold | Flagged | Precision | Recall | Loss on bad approved (k) | Profit forgone (k) | Total (k) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Approve all (no model) | — | 0% | — | 0% | 50,175 | 0 | 50,175 |
| Simple rule (best on this cost) | 0.80 | 17.2% | 0.576 | 0.447 | 23,067 | 5,820 | 28,888 |
| **LightGBM, min-cost (recommended)** | **0.49** | **29.7%** | **0.460** | **0.617** | **19,646** | **8,429** | **28,075** |
| LightGBM, break-even (PD >= 23.1%) | 0.23 | 64.7% | 0.298 | 0.873 | 8,456 | 27,635 | 36,091 |

**Recommendation:** operate at **PD >= 0.49** (min-cost) for a balanced decline/review policy, or at **PD >= 0.23** (break-even) for a growth-tilted policy that approves only when expected margin clears expected loss. The min-cost point cuts total expected loss ~44% vs approve-all (28,075k vs 50,175k) and beats the simple rule's best point (28,075k vs 28,888k) while capturing far more defaulters (61.7% vs 44.7%). The break-even point catches 87.3% but declines more good customers (higher forgone profit) — the right choice depends on growth vs loss appetite.

![Expected loss vs threshold](reports/figures/threshold_cost.png)

> Re-tune `LGD`, `MARGIN`, and the EAD proxy to your portfolio economics; the curve and break-even formula make the trade-off explicit.

## Top drivers (LightGBM)

| Feature | Importance (gain) |
|---|---:|
| `PAY_0` (most recent repayment status) | 376 |
| `BILL_AMT1` (current bill / EAD proxy) | 258 |
| `avg_utilization` | 223 |
| `LIMIT_BAL` | 208 |
| `PAY_AMT1` | 164 |
| `pay_to_bill_ratio_1` | 156 |
| `AGE` | 156 |
| `avg_pay_amt` | 147 |
| `utilization_1` | 137 |

Recent delinquency (`PAY_0`) dominates, followed by balance/utilisation and repayment behaviour — consistent with credit-risk domain expectations. Drivers are **associative, not causal**.

![Feature importance](reports/figures/feature_importance_lgbm.png)

## Watch-outs

- **No out-of-time / vintage split.** The source has no application timestamp, so the split is stratified random. Production models must be validated out-of-time to detect vintage/seasonal drift.
- **Reject inference.** The data contains only accepted/performed accounts (no declined applicants' outcomes). A deployed score trained this way is biased toward the booked population; address with reject inference (reweighting/augmentation) before policy use.
- **Class imbalance.** 22.1% default — handled via balanced class weights and PR-AUC/decile-lift (not accuracy).
- **Calibration.** Brier is reported (LightGBM 0.170, best of the three). Calibrate (isotonic/Platt) before using PDs for pricing/capital; the ranking is reliable, absolute PD levels need calibration.
- **Leakage.** No post-outcome features; engineered features use only observed history. Keep the same point-in-time discipline in production.

- **Scenario economics.** LGD/margin/EAD are illustrative; swap in portfolio-validated values. The framework (expected-loss threshold) is the reusable part.

## Project structure

```
Loan-Default-Risk-Model/
├── README.md
├── requirements.txt
├── data/
│   └── raw/default_of_credit_card_clients.xls
├── src/
│   └── loan_default_model.py          # end-to-end: features, train, eval, threshold
├── outputs/
│   ├── summary.json
│   ├── model_metrics.csv
│   ├── decile_lift_lgbm.csv / decile_lift_rule.csv
│   ├── threshold_expected_loss.csv
│   ├── feature_importance.csv
│   └── test_scored_applicants.csv
└── reports/
    └── figures/
        ├── roc_pr_curves.png
        ├── decile_lift.png
        ├── threshold_cost.png
        └── feature_importance_lgbm.png
```

## Reproduce

```bash
pip install -r requirements.txt
python src/loan_default_model.py
```

Runs in under a minute on CPU (LightGBM). Regenerates `outputs/` and `reports/figures/` deterministically (fixed seed).

## Reference

Yeh, I. C., & Lien, C. H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480. (UCI ML Repository / Kaggle: "Default of Credit Card Clients".)

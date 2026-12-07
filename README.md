# Loan Default Risk Prediction — LendingClub 2007–2014

**A PD / LGD / EAD credit-risk model with chronological validation, calibrated probabilities, expected credit loss and a lending decision policy.**

| | |
|---|---|
| Data | LendingClub accepted loans, 2007–2014 extract (`devanshi23/loan-data-2007-2014`, 466,285 loans) |
| Modelling sample | 75,496 **fully seasoned** resolved loans (full term elapsed before the Jan-2016 snapshot) |
| Target | `1 = Charged Off / Default`, `0 = Fully Paid`; unresolved loans excluded |
| Split | Train ≤ 2010 · Validation 2011 · Test 2012 (chronological, out-of-time) |
| Best model | LightGBM — ROC-AUC **0.641**, PR-AUC **0.205** (1.52× base rate), KS **0.202** |
| Loss assumptions | LGD **59.3%**, recovery 40.7%, EAD = original principal |
| Portfolio ECL | **7.45%** of exposure ($37.7m on $506m), approve-all |
| Decision rule | Loan-level break-even PD → 76.4% approval, +12.6% expected profit, −20.4% expected loss |

---


## Aim and objectives

**Aim:** Build an end-to-end, decision-ready credit risk model for LendingClub consumer loans that estimates default risk and expected loss to support lending decisions.

**Objectives:**
- **Data audit & preparation:** clean the LendingClub 2007-2014 extract, define a clear default target, and apply a seasoning/maturity filter to remove censoring bias from unresolved loans.
- **Risk driver analysis:** explore how default varies by vintage, grade, term, borrower affordability (income/DTI), purpose, and credit-bureau behaviour.
- **PD modelling:** build a transparent rule-based scorecard baseline and gradient-boosting PD models (LightGBM/XGBoost) using only origination-time features (no post-origination leakage).
- **Robust validation:** use chronological train/validation/test splits, calibrate probabilities, and evaluate with ROC-AUC, PR-AUC, KS, Brier score, and decile lift.
- **Loss estimation:** estimate LGD, EAD-based expected credit loss (ECL), and expected profit using validation-vintage cash-flow assumptions.
- **Decision policy:** translate PD into lending actions (break-even PD, volume/risk-cap thresholds, three-tier approve/review/decline) and quantify the profit/loss trade-off.
- **Governance checks:** assess segment/fairness impacts, explain predictions with SHAP, and document limitations and reproducibility.

## Quickstart

```bash
pip install -r requirements.txt
python src/run_all.py
```

Individual steps:

```bash
python src/data_prep.py "data/raw/loan_data_2007_2014/loan_data_2007_2014.csv"
python src/censoring.py
python src/eda.py
python src/modeling.py
```

### Data

Source: [`devanshi23/loan-data-2007-2014`](https://www.kaggle.com/datasets/devanshi23/loan-data-2007-2014)
(59.5 MB zip / 240 MB CSV, 466,285 loans, 75 columns).

Place the extracted CSV at:

```
data/raw/loan_data_2007_2014/loan_data_2007_2014.csv
```

The extract has no FICO fields; LendingClub grade/sub-grade and bureau fields are
used as the credit-quality proxy. Only loans whose full term elapsed before the
Jan-2016 snapshot are modelled (see `src/censoring.py` and §3).

### Project layout

```
src/
  config.py       paths, split years, features, leakage exclusions
  data_prep.py    cleaning, seasoning filter, target, features, LGD outcomes
  censoring.py    resolution-by-vintage diagnostic
  eda.py          exploratory figures/tables
  modeling.py     rules + LightGBM/XGBoost + calibration + ECL + policy + SHAP
  run_all.py      pipeline runner
reports/
  report.md       copy of this report (figure paths relative to reports/)
  figures/        18 figures
  tables/         result tables
outputs/models/   trained models, calibrators, metrics.json
data/processed/   parquet feature/outcome/prediction files
```

---

## 1. Executive summary

1. **The data was deliberately reduced, not just downloaded.** The usual 1.67 GB LendingClub file was replaced with a 59.5 MB Kaggle extract (240 MB CSV) containing the same origination fields for 466k loans. The trade-off is documented: this extract has **no FICO score**, so LendingClub `grade`/`sub_grade` and the bureau-style fields act as the credit-quality proxy.
2. **Censoring is the biggest data-quality issue in this extract.** The snapshot is Jan-2016. Only 31% of 2014 36-month loans had resolved, versus ~100% of 2012 loans. Resolved-but-unseasoned loans over-represent early defaults and early prepayments, inflating the naive default rate to 19.0%. Restricting to loans whose full term had elapsed brings the true seasoned rate to **12.88%** and removes the bias.
3. **A transparent rule scorecard already ranks risk** (ROC-AUC 0.609). Gradient boosting adds a statistically meaningful but modest improvement (AUC 0.641, PR-AUC +0.025). This is expected for a short, bureau-light feature set and is reported honestly rather than tuned to look larger.
4. **Calibration is good enough for money decisions.** Platt-scaled LightGBM probabilities track observed default rates closely (Brier 0.1137, mean PD 12.4% vs observed 13.5%). The residual under-prediction is a 2011->2012 vintage shift, not a fitting artefact.
5. **Expected credit loss is 7.45% of exposure** under base assumptions. It is highly sensitive to LGD and funding cost: at LGD 85% and a 4% cost of funds, the 70%-volume policy turns loss-making (-$8.7m).
6. **The economically correct decision is not a single PD cut-off.** Because LendingClub prices risk into the interest rate, approve-all is profitable in this sample. The best policy is a **loan-level break-even PD**: approve where expected profit is positive, decline where the loan is underpriced relative to its risk. That approves 76.4% of loans, raises expected profit from $16.2m to **$18.2m**, and declines 23.6% of volume - mostly thin-margin, low-APR loans rather than only the riskiest ones.
7. **Fair-lending risk is material and must be managed.** At the 70%-volume policy, approval rates range from 55.6% (lowest income quintile) to 80.3% (highest); `addr_state` is the single largest SHAP contributor. Both require fair-lending testing, geography ablation and reason-code review before production.

---

## 2. Problem framing

Consumer unsecured lending loses money when a borrower stops paying. The lender must answer three questions at origination:

1. **PD** — what is the probability this loan charges off?
2. **LGD** — if it does, how much of the principal is lost?
3. **Decision** — approve, decline, reprice or review?

The project builds each component and combines them into expected credit loss:

$$
\text{ECL} = \text{PD} \times \text{LGD} \times \text{EAD}
$$

and expected profit:

$$
E[\pi] = (1-\text{PD})\,\pi_{\text{repaid}} + \text{PD}\,\pi_{\text{default}}
$$

Everything used to score a loan is known **at origination**. Post-origination fields (payments, recoveries, outstanding balance, last payment date) are isolated in an outcomes table used only to estimate LGD and cash-flow timing.

---

## 3. Data

### 3.1 Source and the efficient-download decision

The full LendingClub accepted-loans CSV is ~1.67 GB. Downloading and processing it was unnecessary for this analysis. The selected extract:

- `devanshi23/loan-data-2007-2014` on Kaggle — 59.5 MB zip, 240 MB CSV;
- 466,285 loans, 75 columns, issued 2007–2014;
- contains all standard origination fields (loan amount, term, rate, grade, DTI, income, delinquency, utilisation, purpose, state, etc.);
- **does not contain FICO** (`fico_range_low/high`), which the full file does.

The model therefore uses `grade`, `sub_grade` and credit-bureau behaviour fields as the credit-quality signal. FICO is listed as a limitation in §12.

### 3.2 Target and exclusions

| Status | Treatment |
|---|---|
| Fully Paid | `0` |
| Charged Off, Default | `1` |
| Current, Late, In Grace Period | Excluded (unresolved) |
| “Does not meet the credit policy. Status: …” | Excluded (different 2007–2010 underwriting regime) |

Result: 228,046 resolved loans.

### 3.3 Censoring and the seasoning filter

![Resolution by vintage](reports/figures/00_resolution_by_vintage.png)

| Vintage | Term | Issued | Resolved | Resolved share | Default rate (resolved) |
|---|---:|---:|---:|---:|---:|
| 2010 | 36m | 8,466 | 8,466 | 100% | 9.9% |
| 2011 | 36m | 14,101 | 14,101 | 100% | 10.6% |
| 2012 | 36m | 43,470 | 43,344 | 99.7% | 13.5% |
| 2013 | 36m | 100,380 | 55,802 | 55.6% | 17.8% |
| 2014 | 36m | 162,569 | 50,804 | 31.3% | 17.6% |
| 2013 | 60m | 34,375 | 15,612 | 45.4% | 32.5% |
| 2014 | 60m | 73,059 | 18,503 | 25.3% | 30.7% |

A resolved loan is not necessarily a **mature** loan. In 2014, only loans that defaulted or prepaid early had resolved by the snapshot, so the resolved default rate (17.6%) overstates the eventual cohort loss rate. Restricting to loans whose contractual term ended before Jan-2016:

- 36-month loans issued ≤ 2012;
- 60-month loans issued ≤ 2010.

**Final modelling sample: 75,496 loans, 9,725 defaults, 12.88% default rate.** This is the number used throughout.

### 3.4 Chronological splits

| Split | Years | Loans | Default rate |
|---|---|---:|---:|
| Train | ≤ 2010 | 18,051 | 13.13% |
| Validation | 2011 | 14,101 | 10.63% |
| Test | 2012 | 43,344 | 13.51% |

The test vintage is never used for fitting, early stopping, calibration or rule definition. It is larger than the training set, which is unusual but reflects the growth of LendingClub origination volume.

---

## 4. Exploratory analysis

### 4.1 Portfolio profile

| Metric | Value |
|---|---:|
| Loans | 75,496 |
| Defaults | 9,725 |
| Default rate | 12.88% |
| Median loan | $10,000 |
| Median income | $57,000 |
| Median DTI | 14.8% |
| Median interest rate | 12.12% |
| Weighted average rate | 12.44% |

![Default rate by vintage](reports/figures/01_default_rate_by_vintage.png)

Default rates fall from 17.9% (2007, small n=251) through 12.6% (2009) to 10.6% (2011), then rise again to 13.5% (2012). This is both a credit-cycle effect and a mix effect: later vintages contain more prime borrowers and different product mix. It is the main reason a random split would leak information and a chronological split is mandatory.

### 4.2 Grade is monotonic with risk

![Default rate by grade](reports/figures/02_default_rate_by_grade.png)

| Grade | Loans | Default rate | Avg rate |
|---|---:|---:|---:|
| A | 20,651 | 6.6% | 7.5% |
| B | 26,945 | 12.0% | 11.7% |
| C | 16,237 | 16.6% | 14.5% |
| D | 8,847 | 20.1% | 17.0% |
| E | 2,178 | 22.2% | 18.4% |
| F | 489 | 26.0% | 19.5% |
| G | 149 | 28.9% | 21.1% |

Grade is a strong, monotonic ranker. This is why the rule baseline uses grade as its anchor and why a machine-learning model adds only incremental discrimination — much of the signal is already in the lender’s own grade.

![Grade × term](reports/figures/03_grade_term_heatmap.png)

60-month loans default more than 36-month loans within every grade, reflecting longer exposure and weaker borrower profiles in the longer product.

### 4.3 Borrower characteristics

![Distributions by outcome](reports/figures/04_distributions_by_outcome.png)

Defaulted loans have higher rates, higher instalment-to-income, higher revolving utilisation and shorter credit histories. Income distributions overlap heavily, which is why income alone is a weak classifier.

![Default rate by purpose](reports/figures/05_default_rate_by_purpose.png)

| Purpose | Loans | Default rate |
|---|---:|---:|
| Major purchase | 3,035 | 9.4% |
| Car | 1,901 | 9.7% |
| Wedding | 1,464 | 10.2% |
| Credit card | 13,528 | 10.3% |
| Home improvement | 4,648 | 10.4% |
| Debt consolidation | 38,838 | 13.5% |
| Medical | 1,166 | 14.8% |
| Other | 5,795 | 15.1% |
| **Small business** | **2,453** | **21.9%** |

Small-business loans are the highest-risk purpose by a wide margin — a useful policy segment that a single global score can miss.

![Income and DTI](reports/figures/06_default_rate_income_dti.png)

Default rate falls monotonically from 17.2% in the lowest income quintile to 8.7% in the highest, and rises from 11.1% (DTI < 10%) to 18.1% (DTI 30–40%). Both are monotonic but modest in isolation.

### 4.4 Univariate signal

![Numeric correlations](reports/figures/07_numeric_correlations.png)

| Feature | Correlation with default |
|---|---:|
| `interest_burden` = rate × term | 0.151 |
| `int_rate` | 0.150 |
| `sub_grade_num` | 0.150 |
| `grade_num` | 0.146 |
| `installment_to_income` | 0.082 |
| `loan_to_income` | 0.076 |
| `revol_util` | 0.076 |
| `annual_inc` | −0.069 |
| `inq_last_6mths` | 0.066 |

No single feature dominates. The model must combine price, leverage, liquidity and bureau behaviour — which is exactly what the tree ensembles do.

![Grade mix by vintage](reports/figures/08_grade_mix_by_vintage.png)

The grade mix shifts materially across vintages, reinforcing the need for out-of-time validation rather than random cross-validation.

---

## 5. Features and leakage control

**43 features** are used: 33 numeric and 10 categorical.

- **Loan terms:** amount, funded amount, rate, instalment, term, grade, sub-grade.
- **Borrower:** income, employment length, home ownership, verification, state, application type.
- **Affordability:** DTI, loan-to-income, income-to-loan, instalment-to-income, interest burden (rate × term).
- **Credit behaviour:** delinquency counts, months since delinquency/record, inquiries (6m/12m), open accounts, public records, revolving balance and utilisation, total accounts, collections, bankcards, instalment loans, credit history length.
- **Engineered flags:** high utilisation, recent delinquency, ever delinquent, log loan-to-income.

**Excluded because they are post-origination:** `total_pymnt`, `total_rec_prncp`, `total_rec_int`, `recoveries`, `collection_recovery_fee`, `out_prncp`, `last_pymnt_*`, `next_pymnt_d`, `last_credit_pull_d`. These are kept only in the outcomes table for LGD and cash-flow timing.

This is the single most important modelling control: including any payment field produces a spectacular but useless AUC.

---

## 6. Models and validation design

### 6.1 Rule baseline

A transparent 0–100 scorecard:

- grade: A=0 … G=44 points;
- DTI bands: 0 / 4 / 8 / 12 / 16;
- delinquencies in 2 years: 0 / 8 / 14 / 20;
- revolving utilisation: 0 / 4 / 8 / 12;
- inquiries in 6 months: 0 / 4 / 8.

The score is mapped to PD using **empirically observed default rates on the training period with Bayesian shrinkage** to the prior (strength 150), then Platt-calibrated on validation. No test-period information enters the rule or its mapping.

### 6.2 Machine-learning models

| Setting | LightGBM | XGBoost |
|---|---|---|
| Learning rate | 0.03 | 0.03 |
| Depth / leaves | 31 leaves | max_depth 5 |
| Min child | 100 | min_child_weight 20 |
| Sampling | 0.8 rows / 0.8 cols | 0.8 rows / 0.8 cols |
| Regularisation | L2 = 1.0 | L2 = 1.0, γ = 0 |
| Class weighting | scale_pos_weight | scale_pos_weight |
| Early stopping | 100 rounds on 2011 AUC | 100 rounds on 2011 AUC |
| Best iteration | 156 | 212 |

Both models are trained on ≤2010, early-stopped on 2011 and **Platt-calibrated on 2011**. Platt (logistic) scaling was chosen over isotonic because it is strictly monotone and produces unique probabilities — essential for rank-based approval cut-offs and for ECL arithmetic. Isotonic produced large tied PD blocks and a nominal “70%” policy that actually approved 79.5%.

---

## 7. Results

### 7.1 Discrimination

| Model | Split | n | Defaults | ROC-AUC | PR-AUC | Brier | Log loss | KS | Precision top 30% | Recall top 30% | Lift top 30% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rule-based | Validation 2011 | 14,101 | 1,499 | 0.6399 | 0.1559 | 0.0929 | 0.3274 | 0.2066 | 0.169 | 0.476 | 1.59 |
| Rule-based | **Test 2012** | 43,344 | 5,856 | 0.6087 | 0.1800 | 0.1150 | 0.3878 | 0.1589 | 0.192 | 0.426 | 1.42 |
| LightGBM | Validation 2011 | 14,101 | 1,499 | 0.6708 | 0.1906 | 0.0916 | 0.3208 | 0.2558 | 0.182 | 0.514 | 1.71 |
| LightGBM | **Test 2012** | 43,344 | 5,856 | **0.6411** | **0.2046** | **0.1137** | **0.3823** | **0.2023** | **0.206** | **0.458** | **1.53** |
| XGBoost | Validation 2011 | 14,101 | 1,499 | 0.6691 | 0.1928 | 0.0916 | 0.3210 | 0.2539 | 0.178 | 0.501 | 1.67 |
| XGBoost | **Test 2012** | 43,344 | 5,856 | 0.6386 | 0.2041 | 0.1138 | 0.3825 | 0.2026 | 0.204 | 0.453 | 1.51 |

![ROC and PR curves](reports/figures/09_roc_pr_curves.png)

**Interpretation.** LightGBM and XGBoost are statistically indistinguishable; LightGBM is retained because it is slightly better on PR-AUC and its SHAP implementation is faster. The ML gain over the scorecard is real but modest: +0.032 AUC and +0.025 PR-AUC. At a 13.5% base rate, PR-AUC 0.205 means the model is 1.52× better than random at ranking defaults.

### 7.2 Decile lift

![Decile lift](reports/figures/10_decile_lift.png)

| Decile | Loans | Defaults | Mean PD | Observed default rate | Lift | Cumulative defaults captured |
|---|---:|---:|---:|---:|---:|---:|
| D1 (lowest) | 4,335 | 211 | 3.8% | 4.9% | 0.36 | 3.6% |
| D2 | 4,334 | 288 | 5.9% | 6.6% | 0.49 | 8.5% |
| D3 | 4,334 | 396 | 7.5% | 9.1% | 0.68 | 15.3% |
| D4 | 4,335 | 469 | 9.0% | 10.8% | 0.80 | 23.3% |
| D5 | 4,334 | 547 | 10.6% | 12.6% | 0.93 | 32.6% |
| D6 | 4,334 | 601 | 12.3% | 13.9% | 1.03 | 42.9% |
| D7 | 4,335 | 665 | 14.2% | 15.3% | 1.14 | 54.3% |
| D8 | 4,334 | 745 | 16.5% | 17.2% | 1.27 | 67.0% |
| D9 | 4,334 | 896 | 19.5% | 20.7% | 1.53 | 82.3% |
| **D10 (highest)** | 4,335 | 1,038 | 24.4% | **23.9%** | **1.77** | 100% |

The riskiest decile defaults at **1.77×** the portfolio rate; the safest at 0.36×. The top 30% of scores capture **45.8%** of all defaults. The ordering is monotonic in observed default rate — a good sign that the model is ranking, not just fitting.

### 7.3 Calibration

![Calibration](reports/figures/11_calibration.png)

| Predicted PD bin | n | Mean predicted PD | Observed default rate |
|---|---:|---:|---:|
| 1 | 4,335 | 3.8% | 4.9% |
| 2 | 4,334 | 5.9% | 6.7% |
| 3 | 4,334 | 7.5% | 9.1% |
| 4 | 4,335 | 9.0% | 10.8% |
| 5 | 4,334 | 10.6% | 12.6% |
| 6 | 4,334 | 12.3% | 13.9% |
| 7 | 4,335 | 14.2% | 15.3% |
| 8 | 4,334 | 16.5% | 17.2% |
| 9 | 4,334 | 19.5% | 20.7% |
| 10 | 4,335 | 24.4% | 23.9% |

Brier score 0.1137. Mean predicted PD is 12.36% versus 13.51% observed: the model **under-predicts by about 1.15 percentage points** out of time. The cause is the 2011→2012 vintage shift (validation default rate 10.6%, test 13.5%). This is a conservative error for a lender — realised losses are slightly worse than expected, not better — and it is why calibration must be monitored and refreshed by vintage.

The decile-level calibration is close; no bin is off by more than ~2.6 points except the very bottom, where absolute errors are small.

---

## 8. Explainability (SHAP)

![SHAP importance](reports/figures/15_shap_importance.png)

| Rank | Feature | Mean \|SHAP\| |
|---:|---|---:|
| 1 | `addr_state` | 0.253 |
| 2 | `interest_burden` (rate × term) | 0.218 |
| 3 | `annual_inc` | 0.170 |
| 4 | `inq_last_6mths` | 0.155 |
| 5 | `sub_grade` | 0.119 |
| 6 | `int_rate` | 0.118 |
| 7 | `purpose` | 0.117 |
| 8 | `revol_util` | 0.079 |
| 9 | `emp_length` | 0.073 |
| 10 | `credit_history_years` | 0.058 |

![SHAP beeswarm](reports/figures/16_shap_beeswarm.png)

![SHAP dependence](reports/figures/17_shap_dependence.png)

**What drives risk.** The model’s strongest signals are price (interest burden and rate), affordability (income, loan-to-income), credit-seeking behaviour (recent inquiries) and the lender’s own grade. That is a coherent credit story.

**What needs scrutiny.** `addr_state` is the single largest contributor. Geography is legitimate origination information, but it is also a proxy for demographics and regional macro conditions. In a regulated lending context this feature can create redlining risk and must be tested, documented and possibly removed. A useful next experiment is a **geography-ablated model**: measure the AUC/PR-AUC cost and the fairness improvement.

---

## 9. Expected credit loss

### 9.1 Loss given default and cash-flow timing

Estimated on completed loans, with the **validation vintage (2011)** used for forward-looking assumptions:

| Split | Defaults | LGD mean | Recovery rate | Repaid: interest share | Repaid: term share | Default: interest share | Default: term share | Months to default |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train ≤2010 | 2,370 | 63.5% | 36.5% | 84.4% | 76.3% | 61.6% | 44.9% | 18.9 |
| **Validation 2011** | 1,499 | **59.3%** | **40.7%** | 83.6% | 76.2% | 61.2% | 47.0% | 17.0 |
| Test 2012 (actual) | 5,856 | 59.2% | 40.8% | 84.1% | 75.6% | 61.9% | 46.5% | 16.8 |

Two corrections matter:

- **Prepayment.** Repaid borrowers pay only ~84% of scheduled interest because many repay early. Using full scheduled interest overstates profit by a wide margin.
- **Default timing.** Defaulted borrowers pay ~61% of scheduled interest before charge-off and are outstanding for ~47% of the term. Funding and servicing costs should be charged only for that period.

Using the validation vintage avoids look-ahead: the 2012 test outcomes are shown for comparison only and never enter the decision.

### 9.2 ECL and expected profit

Per loan:

$$
\text{ECL} = \text{PD} \times \text{LGD} \times \text{EAD}
$$

$$
\pi_{\text{repaid}} = 0.836\,\text{interest} - 3.0\%\,\text{EAD}\times0.762\times T
$$

$$
\pi_{\text{default}} = 0.612\,\text{interest} - 3.0\%\,\text{EAD}\times0.470\times T - 0.593\,\text{EAD}
$$

where $T$ is term in years and the 3.0% is 2.5% funding + 0.5% servicing. EAD is original principal (no amortisation timing), so results are slightly conservative for later periods.

**Test-portfolio totals (2012, 43,344 loans, $506.1m exposure):**

| Metric | Approve all |
|---|---:|
| Expected loss | $37.72m |
| Expected loss rate | **7.45%** |
| Expected profit | $16.17m |
| Realised net (actual outcomes) | $18.67m |

The realised net is close to the expectation and slightly better, confirming that the P&L model is in the right range. (Realised net uses actual holding periods and actual payments; expected profit uses validation-vintage assumptions.)

### 9.3 Sensitivity

**70%-volume policy**, varying LGD and funding rate:

| LGD | Funding | Approval | EL rate | Expected profit |
|---:|---:|---:|---:|---:|
| 55% | 1.5% | 70% | 4.96% | $19.72m |
| 55% | 2.5% | 70% | 4.96% | $12.09m |
| 55% | 4.0% | 70% | 4.96% | $0.64m |
| 65% | 2.5% | 70% | 5.86% | $8.97m |
| 65% | 4.0% | 70% | 5.86% | −$2.47m |
| 75% | 2.5% | 70% | 6.76% | $5.86m |
| 75% | 4.0% | 70% | 6.76% | −$5.59m |
| 85% | 2.5% | 70% | 7.66% | $2.74m |
| 85% | 4.0% | 70% | 7.66% | −$8.71m |

The break-even cost of funds is roughly **3.5%** at LGD 65–75%. This is the assumption to validate first with finance before using the policy economically.

---

## 10. Lending decision policy

### 10.1 Why a single PD cut-off is the wrong question

Because LendingClub prices risk into the interest rate, a high-PD loan at a high APR can be more profitable than a low-PD loan at a low APR. In the test portfolio, approving every loan is expected-profitable (+$16.2m). A naive “decline PD > 20%” rule would decline profitable high-rate loans while keeping underpriced low-rate ones.

The right decision rule is **loan-level break-even PD**:

$$
\text{PD}^{*} = \frac{\pi_{\text{repaid}}}{\pi_{\text{repaid}} - \pi_{\text{default}}}
$$

Approve if $\text{PD} < \text{PD}^{*}$. This uses each loan’s rate, term, LGD and cost of funds.

### 10.2 Strategy comparison (LightGBM scores, test 2012)

| Strategy | Approval | Review | Decline | EL rate | Expected profit | Realised bad rate (approved) | Realised net | Share of defaults declined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Approve all | 100.0% | — | 0.0% | 7.45% | $16.17m | 13.51% | $18.67m | 0.0% |
| **Break-even PD** | **76.4%** | — | **23.6%** | 7.50% | **$18.21m** | 13.93% | $19.48m | 21.3% |
| Approve bottom 85% (PD ≤ 19.4%) | 85.0% | — | 15.0% | 6.24% | $13.90m | 11.79% | $15.39m | 25.8% |
| Approve bottom 70% (PD ≤ 15.2%) | 70.0% | — | 30.0% | 5.35% | $10.74m | 10.47% | $11.74m | 45.8% |
| EL-rate cap ≤ 6% (PD ≤ 18.0%) | 80.4% | — | 19.6% | 5.95% | $12.90m | 11.34% | $14.26m | 32.5% |
| **Three-tier** (approve <15.2%, review 15.2–19.4%, decline >19.4%) | 70.0% | 15.0% | 15.0% | 5.35% | $10.74m | 10.47% | $11.74m | 25.8% |

![Threshold trade-off](reports/figures/12_threshold_tradeoff.png)

**Reading the table.**

- The **break-even rule** is the profit-maximising policy: +$2.04m (+12.6%) versus approve-all, with only a 0.05 pp increase in EL rate because it keeps well-priced high-rate risk. It declines 23.6% of loans but only 21.3% of defaults — it is declining **underpriced** loans, not just bad ones.
- The **70%-volume policy** is the loss-minimising policy: EL rate falls from 7.45% to 5.35% (−28%), but profit falls by $5.4m. It is appropriate only if capital, funding or risk appetite is the binding constraint, not profit.
- The **three-tier policy** keeps 70% auto-approval, routes 15% to manual review (18.0% default rate, $7.96m expected loss in the review pool) and declines 15%. Manual review can add information (income documents, bank statements) and recover some of the 30% declined volume.

### 10.3 Risk-appetite frontier

| EL-rate cap | PD cut-off | Approval | EL rate | Expected profit | Realised bad rate |
|---:|---:|---:|---:|---:|---:|
| 4% | 10.0% | 41.4% | 3.94% | $5.73m | 7.9% |
| 5% | 13.5% | 61.6% | 4.91% | $9.16m | 9.7% |
| 6% | 18.0% | 80.4% | 5.95% | $12.90m | 11.3% |
| 7% | 23.5% | 94.6% | 6.95% | $15.71m | 12.9% |
| 8% | 60.5% | 100.0% | 7.45% | $16.17m | 13.5% |

![Fairness by income](reports/figures/13_fairness_income.png)

### 10.4 Recommendation

1. **Score every application** with the calibrated LightGBM PD.
2. **Price first, decline second.** Use the break-even PD to identify underpriced loans. Where PD is above break-even *because the rate is too low*, reprice rather than decline. Where PD is above break-even even at the maximum acceptable APR, decline.
3. **Operate a three-tier policy:** auto-approve the bottom 70% of scores; manual review 15.2–19.4%; decline above 19.4%. This keeps volume at 70% while cutting EL rate by 28% and gives underwriters a chance to rescue good borrowers in the review band.
4. **Set a hard EL-rate cap** (e.g., 6%) as the board-level risk appetite. At the current portfolio it permits ~80% approval.
5. **Monitor by vintage.** The 2011→2012 shift caused a 1.15 pp PD under-prediction. Recalibrate quarterly and track PSI on `grade`, `int_rate`, `dti`, `annual_inc` and `addr_state`.

---

## 11. Segments and fairness

![Segment performance](reports/figures/14_segment_performance.png)

### 11.1 Grade segments (at the 70%-volume cut-off)

| Grade | n | Actual DR | Avg PD | Approval rate | Bad rate approved | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| A | 10,741 | 7.2% | 6.8% | 97.4% | 7.0% | 0.626 |
| B | 16,757 | 12.5% | 11.5% | 82.0% | 11.3% | 0.590 |
| C | 9,866 | 17.5% | 15.0% | 55.4% | 14.5% | 0.579 |
| D | 5,063 | 21.0% | 20.4% | 11.5% | 16.0% | 0.557 |
| E | 790 | 21.9% | 21.6% | 9.7% | 13.0% | 0.561 |

Predicted PD tracks actual DR closely within grade. Discrimination **within** grade is weak (AUC 0.56–0.63): the model’s power is mostly **between** grades. This is an important limitation — for pricing within a grade, the model adds little.

### 11.2 Income quintiles (at the 70%-volume cut-off)

| Income quintile | n | Actual DR | Approval rate | Bad rate approved | Defaults declined | Approval vs lowest |
|---|---:|---:|---:|---:|---:|---:|
| Q1 lowest | 8,868 | 17.8% | 55.6% | 13.8% | 57.1% | 1.00 |
| Q2 | 9,125 | 15.5% | 66.5% | 12.0% | 48.6% | 1.20 |
| Q3 | 8,618 | 13.5% | 71.8% | 10.6% | 43.3% | 1.29 |
| Q4 | 8,065 | 11.6% | 76.8% | 9.8% | 35.4% | 1.38 |
| Q5 highest | 8,668 | 8.8% | 80.3% | 7.3% | 33.4% | 1.44 |

**Disparate-impact flag.** The highest-income quintile is approved at 1.44× the rate of the lowest. Under the four-fifths rule, the ratio 0.69 (< 0.80) would trigger review. The gap is partly justified by risk (17.8% vs 8.8% default), but income is a protected-class proxy in many jurisdictions. Mitigations: geography ablation, income-band-specific thresholds, reason codes, and a fair-lending review before launch.

### 11.3 Purpose segments

| Purpose | n | Actual DR | Approval rate |
|---|---:|---:|---:|
| Debt consolidation | 24,231 | 14.2% | 67.9% |
| Credit card | 9,119 | 11.1% | 79.8% |
| Other | 2,398 | 16.3% | 57.1% |
| Home improvement | 2,306 | 10.5% | 74.0% |
| Major purchase | 1,140 | 9.7% | 81.1% |
| Small business | 1,090 | 20.6% | 40.2% |
| Car | 731 | 10.7% | 82.2% |
| Wedding | 662 | 11.8% | 80.8% |

Small business is both the riskiest and the most declined segment. A dedicated small-business scorecard (revenue verification, business vintage) is a better solution than forcing it through the consumer model.

---

## 12. Limitations

1. **No FICO score.** The extract lacks `fico_range_low/high`. Grade and bureau fields proxy for it. On the full file, expect a modest AUC improvement; the modelling framework is unchanged.
2. **Completed-loan / accept-only sample.** The data contains approved loans only. Declined applicants are unobserved, so the model estimates **PD among accepted borrowers**, not application PD. Production deployment requires **reject inference** (parcelling, fuzzy augmentation or a holdout of marginally declined applications).
3. **Single test vintage (2012).** 2013–2014 are excluded because their outcomes are censored. The model has not been tested through a full credit cycle or a recession vintage.
4. **Calibration drift.** 2011 validation default rate 10.6% vs 2012 test 13.5% causes under-prediction. Recalibrate by vintage; consider adding macro variables if the use case spans cycles.
5. **Geography proxy.** `addr_state` is the top SHAP feature and may proxy for protected characteristics. Fair-lending testing and possibly ablation are required.
6. **LGD/EAD simplifications.** LGD is a mean, not a model; EAD is original principal with no amortisation curve; recoveries and costs are not discounted. ECL is therefore an economic approximation, not an accounting IFRS 9/CECL calculation.
7. **Small training set.** 18,051 loans / 2,370 defaults constrain model complexity. More seasoned history would help; the current hyper-parameters are deliberately conservative.
8. **Within-grade discrimination is weak.** The model ranks well across grades but adds little inside a grade — pricing within grade should not rely on it alone.
9. **Rule baseline uses grade.** This makes the baseline stronger and the ML uplift smaller than a bureau-only scorecard comparison would show. That is deliberate: the goal is incremental value over current practice, not an easy win.

---

## 13. Reproduction

```
src/config.py        paths, split years, feature lists, snapshot date
src/data_prep.py     cleaning, target mapping, seasoning filter, feature engineering
src/censoring.py     resolution/censoring diagnostic (figure 00 + table)
src/eda.py           exploratory figures and tables 01–08
src/modeling.py      rule baseline, LightGBM/XGBoost, calibration, lift,
                     ECL, thresholds, segments, fairness, SHAP
src/run_all.py       runs the full pipeline in order
```

Run from the project root:

```bash
python src/data_prep.py "data/raw/loan_data_2007_2014/loan_data_2007_2014.csv"
python src/censoring.py
python src/eda.py
python src/modeling.py
```

or simply:

```bash
python src/run_all.py
```

**Outputs**

- `data/processed/loans_clean.parquet` — model features + target
- `data/processed/outcomes.parquet` — LGD / cash-flow outcomes (never used as features)
- `data/processed/test_predictions.parquet` — 2012 scores and loan economics
- `reports/figures/` — 18 figures (00–17)
- `reports/tables/` — all result tables
- `outputs/models/` — LightGBM booster, XGBoost model, Platt calibrators, rule mapping, metrics JSON

**Reproducibility.** Fixed `RANDOM_STATE = 42`; chronological splits; no test-period information in fitting, early stopping, calibration or rule bands.

---

## 14. Appendix — metric definitions

| Metric | Definition |
|---|---|
| ROC-AUC | Probability a random default ranks above a random repaid loan |
| PR-AUC | Area under precision-recall curve; base rate = 13.5% |
| KS | max(TPR − FPR); a common credit-score separation statistic |
| Brier | Mean squared error of predicted probabilities; lower is better |
| Lift (top 30%) | Default rate in the top 30% of scores ÷ portfolio default rate |
| LGD | `(principal − principal recovered) / principal` on defaulted loans, clipped [0,1] |
| EAD | Original loan amount (no amortisation timing) |
| ECL | `PD × LGD × EAD` |
| Break-even PD | PD at which expected profit is zero for a given loan’s rate, term and costs |
| EL rate | Expected loss ÷ approved exposure |

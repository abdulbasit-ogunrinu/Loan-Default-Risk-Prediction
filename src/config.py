"""Central configuration for the Loan Default Risk Prediction project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
MODELS = ROOT / "outputs" / "models"

for p in (DATA_RAW, DATA_PROCESSED, FIGURES, TABLES, MODELS):
    p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Data snapshot: latest payment/credit-pull activity in the extract is Jan-2016.
# A loan is only usable if its full contractual term had elapsed by then,
# otherwise its outcome is censored (30% of 2014 loans had resolved vs ~100% of
# 2012 36-month loans).
SNAPSHOT_DATE = "2016-01-01"

# Chronological splits (issue year) on the fully seasoned sample
TRAIN_END_YEAR = 2010
VALID_YEAR = 2011
TEST_START_YEAR = 2012
TEST_END_YEAR = 2012

# Loans with a final outcome only. 1 = default / charge-off, 0 = fully paid.
DEFAULT_STATUSES = {"Charged Off", "Default"}
PAID_STATUSES = {"Fully Paid"}

# ---------------------------------------------------------------------------
# Origination-time feature set (nothing observed after the loan is issued)
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "loan_amnt",
    "funded_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "mths_since_last_major_derog",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "open_acc_6m",
    "open_act_il",
    "open_il_12m",
    "open_il_24m",
    "mths_since_rcnt_il",
    "total_bal_il",
    "il_util",
    "open_rv_12m",
    "open_rv_24m",
    "max_bal_bc",
    "all_util",
    "total_rev_hi_lim",
    "inq_fi",
    "total_cu_tl",
    "inq_last_12m",
    "mort_acc",
    "pub_rec_bankruptcies",
    "acc_open_past_24mths",
    "avg_cur_bal",
    "bc_open_to_buy",
    "bc_util",
    "num_actv_bc_tl",
    "num_actv_rev_tl",
    "num_bc_tl",
    "num_il_tl",
    "pct_tl_nvr_dlq",
    # engineered
    "loan_to_income",
    "income_to_loan",
    "installment_to_income",
    "interest_burden",
    "credit_history_years",
    "fico_mid",
    "term_months",
    "grade_num",
    "sub_grade_num",
    "high_util",
    "recent_delinq",
    "ever_delinq",
    "loan_income_log",
]

CATEGORICAL_FEATURES = [
    "term",
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose",
    "initial_list_status",
    "application_type",
    "addr_state",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "is_default"

# Fields that must never enter the model (post-origination leakage)
POST_ORIGINATION = [
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
]

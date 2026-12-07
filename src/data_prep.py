"""Load, clean and featurise the LendingClub accepted-loans sample.

Only origination-time information is kept as model features. Post-origination
fields (payments, recoveries, last payment dates, outstanding balance) are
isolated in a separate outcomes table used solely for LGD estimation.
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config as C


RAW_COLUMNS = [
    "id", "loan_amnt", "funded_amnt", "funded_amnt_inv", "term", "int_rate",
    "installment", "grade", "sub_grade", "emp_title", "emp_length",
    "home_ownership", "annual_inc", "verification_status", "issue_d",
    "loan_status", "purpose", "title", "zip_code", "addr_state", "dti",
    "delinq_2yrs", "earliest_cr_line", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "initial_list_status", "out_prncp", "total_pymnt", "total_rec_prncp",
    "total_rec_int", "total_rec_late_fee", "recoveries",
    "collection_recovery_fee", "last_pymnt_d", "last_pymnt_amnt",
    "collections_12_mths_ex_med", "mths_since_last_major_derog",
    "application_type", "acc_now_delinq", "tot_coll_amt", "tot_cur_bal",
    "open_acc_6m", "open_act_il", "open_il_12m", "open_il_24m",
    "mths_since_rcnt_il", "total_bal_il", "il_util", "open_rv_12m",
    "open_rv_24m", "max_bal_bc", "all_util", "total_rev_hi_lim", "inq_fi",
    "total_cu_tl", "inq_last_12m", "mort_acc", "pub_rec_bankruptcies",
    "acc_open_past_24mths", "avg_cur_bal", "bc_open_to_buy", "bc_util",
    "num_actv_bc_tl", "num_actv_rev_tl", "num_bc_tl", "num_il_tl",
    "pct_tl_nvr_dlq",
]


def _read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=lambda c: c in RAW_COLUMNS, low_memory=False)
    # LendingClub exports end with footer rows such as "Total amount funded..."
    df = df[df["id"].notna()].copy()
    return df


def _status_to_target(s: str) -> float:
    # Exactly-matched resolved statuses only.  "Does not meet the credit policy"
    # variants belong to a different (2007-2010) underwriting regime and are
    # excluded rather than mixed into the modern policy population.
    s = str(s).strip()
    if s in C.PAID_STATUSES:
        return 0.0
    if s in C.DEFAULT_STATUSES:
        return 1.0
    return np.nan


def _parse_emp_length(x):
    if pd.isna(x):
        return np.nan
    x = str(x).strip().lower()
    if "10+" in x:
        return 10.0
    m = re.search(r"(\d+)", x)
    return float(m.group(1)) if m else np.nan


def _pct(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace("%", "", regex=False), errors="coerce")


def _month_date(series: pd.Series) -> pd.Series:
    """Parse LendingClub month strings in either 'Dec-2011' or 'Dec-11' form."""
    out = pd.to_datetime(series, format="%b-%Y", errors="coerce")
    if out.isna().any():
        out = out.fillna(pd.to_datetime(series, format="%b-%y", errors="coerce"))
    return out


def build(raw_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = _read(raw_path)
    print(f"raw rows: {len(df):,}")

    df["is_default"] = df["loan_status"].map(_status_to_target)
    df = df[df["is_default"].notna()].copy()
    print(f"completed outcomes (Fully Paid / Charged Off / Default): {len(df):,}")
    # Dates
    df["issue_d"] = _month_date(df["issue_d"])
    df["earliest_cr_line"] = _month_date(df["earliest_cr_line"])
    df["issue_year"] = df["issue_d"].dt.year
    df = df[df["issue_year"].between(2007, 2016)].copy()

    # Numeric cleanup
    df["int_rate"] = _pct(df["int_rate"])
    df["revol_util"] = _pct(df["revol_util"])
    df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)").astype(float)
    df["term"] = df["term"].astype(str).str.strip()
    for c in ["annual_inc", "loan_amnt", "installment", "revol_bal", "dti"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Seasoning filter: keep only loans whose contractual term had fully elapsed
    # at the snapshot.  Completed-but-unseasoned loans are a biased sample (early
    # prepayments and early defaults are over-represented).
    df = df[df["term_months"].isin([36.0, 60.0])].copy()
    maturity = df["issue_d"] + pd.to_timedelta(df["term_months"] * 30.44, unit="D")
    df = df[maturity <= pd.Timestamp(C.SNAPSHOT_DATE)].copy()
    print(f"seasoned loans (full term before {C.SNAPSHOT_DATE}): {len(df):,}")

    # Plausibility clips (origination data quality)
    df["annual_inc"] = df["annual_inc"].clip(lower=1000, upper=df["annual_inc"].quantile(0.999))
    df["dti"] = df["dti"].clip(lower=-1, upper=100)
    if {"fico_range_low", "fico_range_high"}.issubset(df.columns):
        df["fico_range_low"] = df["fico_range_low"].clip(300, 850)
        df["fico_range_high"] = df["fico_range_high"].clip(300, 850)
    df["revol_util"] = df["revol_util"].clip(0, 200)
    df["loan_amnt"] = df["loan_amnt"].clip(lower=500)

    df["emp_length"] = df["emp_length"].map(_parse_emp_length)
    df["emp_length"] = df["emp_length"].fillna(-1).astype(int).astype(str)

    # --- Feature engineering (all available at origination) ---------------
    if {"fico_range_low", "fico_range_high"}.issubset(df.columns):
        df["fico_mid"] = df[["fico_range_low", "fico_range_high"]].mean(axis=1).round(1)
    else:
        df["fico_mid"] = np.nan
    df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"]
    df["income_to_loan"] = df["annual_inc"] / df["loan_amnt"]
    df["installment_to_income"] = (df["installment"] * 12) / df["annual_inc"]
    df["interest_burden"] = (df["int_rate"] / 100) * (df["term_months"] / 12)
    df["credit_history_years"] = (df["issue_d"] - df["earliest_cr_line"]).dt.days / 365.25
    df["credit_history_years"] = df["credit_history_years"].clip(0, 80)
    df["high_util"] = (df["revol_util"] > 80).astype(int)
    df["recent_delinq"] = (df["delinq_2yrs"] > 0).astype(int)
    df["ever_delinq"] = df["mths_since_last_delinq"].notna().astype(int)
    df["loan_income_log"] = np.log1p(df["loan_to_income"].clip(lower=0))

    grade_map = {g: i + 1 for i, g in enumerate("ABCDEFG")}
    df["grade_num"] = df["grade"].map(grade_map)
    sg = df["sub_grade"].astype(str)
    df["sub_grade_num"] = sg.map(
        lambda s: (ord(s[0]) - 64 - 1) * 5 + int(s[1]) if len(s) == 2 and s[1].isdigit() else np.nan
    )

    # Categoricals: keep as strings, fill missing with explicit level
    for c in C.CATEGORICAL_FEATURES:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().replace({"nan": "Unknown", "None": "Unknown"})
            df.loc[df[c].isin(["", "nan"]), c] = "Unknown"

    keep = (
        ["id", "issue_d", "issue_year", "loan_status", "is_default"]
        + C.ALL_FEATURES
        + ["annual_inc", "purpose", "grade", "fico_mid", "loan_amnt", "int_rate"]
    )
    keep = list(dict.fromkeys([c for c in keep if c in df.columns]))
    model_df = df[keep].copy()

    outcomes = df[["id", "issue_d", "is_default", "loan_amnt", "int_rate", "term_months",
                   "installment", "total_pymnt", "total_rec_prncp", "total_rec_int",
                   "last_pymnt_d", "recoveries", "collection_recovery_fee"]].copy()
    outcomes["realised_loss"] = (outcomes["loan_amnt"] - outcomes["total_rec_prncp"]).clip(lower=0)
    outcomes["lgd"] = (outcomes["realised_loss"] / outcomes["loan_amnt"]).clip(0, 1)

    # Drop rows missing the core origination inputs
    core = ["annual_inc", "loan_amnt", "dti", "int_rate", "grade"]
    model_df = model_df.dropna(subset=[c for c in core if c in model_df.columns]).copy()
    outcomes = outcomes[outcomes["id"].isin(model_df["id"])].copy()
    print(f"final modelling rows: {len(model_df):,}; default rate: {model_df['is_default'].mean():.3%}")
    return model_df, outcomes


if __name__ == "__main__":
    raw = sys.argv[1] if len(sys.argv) > 1 else str(C.DATA_RAW / "accepted_sample.csv")
    model_df, outcomes = build(raw)
    model_df.to_parquet(C.DATA_PROCESSED / "loans_clean.parquet", index=False)
    outcomes.to_parquet(C.DATA_PROCESSED / "outcomes.parquet", index=False)
    print("saved ->", C.DATA_PROCESSED / "loans_clean.parquet")

"""Model train/evaluation pipeline for the LendingClub credit-risk project.

Models
------
1. Rule-based scorecard (transparent baseline)
2. LightGBM
3. XGBoost

Validation is chronological: train <= 2010, validate 2011 (early stopping +
Platt calibration), test 2012.  Everything that defines a rule, a
hyper-parameter or a calibration curve is learned before the test vintage.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 130, "axes.titlesize": 12, "axes.titleweight": "bold"})
MODEL_COLORS = {"Rule-based": "#7F7F7F", "LightGBM": "#2E86AB", "XGBoost": "#D1495B"}

FUNDING_RATE = 0.025     # annual cost of funds
SERVICING_RATE = 0.005   # annual servicing cost
TARGET = C.TARGET


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def savefig(fig, name):
    fig.savefig(C.FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figure ->", name)


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt_fit(raw, y):
    """Fit a Platt (logistic) calibration map on validation scores.

    Platt scaling is strictly monotone, so it preserves the model ranking while
    producing smooth, unique probabilities - important for rank-based approval
    cut-offs and expected-loss arithmetic.
    """
    lr = LogisticRegression(solver="lbfgs")
    lr.fit(_logit(raw).reshape(-1, 1), y)
    return lr


def platt_apply(lr, raw):
    return lr.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]


def metrics(y, p, threshold=0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    # Top-30% risk band: useful when a fixed probability cut-off is arbitrary
    k = max(int(round(0.30 * len(y))), 1)
    top_idx = np.argsort(-p)[:k]
    top_precision = float(y[top_idx].mean())
    top_recall = float(y[top_idx].sum() / y.sum())
    return {
        "n": int(len(y)),
        "defaults": int(y.sum()),
        "default_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ks": ks_stat(y, p),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "precision_top30": top_precision,
        "recall_top30": top_recall,
        "lift_top30": top_precision / float(y.mean()),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def decile_table(y, p, label):
    d = pd.DataFrame({"y": y, "p": p})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), 10, labels=[f"D{i}" for i in range(1, 11)])
    g = d.groupby("decile", observed=True).agg(n=("y", "size"), defaults=("y", "sum"), mean_pd=("p", "mean"),
                                               default_rate=("y", "mean")).reset_index()
    overall = d["y"].mean()
    g["lift"] = g["default_rate"] / overall
    g["cumulative_defaults"] = g["defaults"].cumsum()
    g["cumulative_capture"] = g["cumulative_defaults"] / d["y"].sum()
    g["model"] = label
    return g


def calibration_table(y, p, label, bins=10):
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d["p"], bins, duplicates="drop")
    t = d.groupby("bin", observed=True).agg(n=("y", "size"), mean_pd=("p", "mean"), observed=("y", "mean")).reset_index(drop=True)
    t["model"] = label
    return t


def segment_metrics(df, label, prob_col, approve_threshold):
    rows = []
    for seg, g in df.groupby("segment", observed=True):
        if len(g) < 200:
            continue
        y = g["is_default"].astype(int)
        p = g[prob_col].clip(1e-6, 1 - 1e-6)
        row = {
            "model": label, "segment_type": g["segment_type"].iloc[0], "segment": str(seg),
            "n": len(g), "default_rate": float(y.mean()), "avg_pd": float(p.mean()),
            "approval_rate": float((p < approve_threshold).mean()),
        }
        if y.nunique() == 2:
            row["roc_auc"] = float(roc_auc_score(y, p))
            row["pr_auc"] = float(average_precision_score(y, p))
        else:
            row["roc_auc"] = np.nan
            row["pr_auc"] = np.nan
        approved = p < approve_threshold
        row["bad_rate_approved"] = float(y[approved].mean()) if approved.any() else np.nan
        row["defaults_captured_in_approvals"] = int(y[approved].sum())
        row["defaults_declined"] = int(y[~approved].sum())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# rule-based scorecard
# ---------------------------------------------------------------------------
def rule_score(df):
    """Transparent 0-100 risk score built from the traditional credit factors.

    Points increase with risk.  Bands are standard credit-policy bands, not
    fitted to the test period.
    """
    grade_pts = {"A": 0, "B": 6, "C": 12, "D": 20, "E": 28, "F": 36, "G": 44}
    score = df["grade"].astype(str).map(grade_pts).fillna(22)
    dti = df["dti"].fillna(df["dti"].median())
    score = score + np.select(
        [dti < 10, dti < 20, dti < 30, dti < 40],
        [0, 4, 8, 12],
        default=16,
    )
    delinq = df["delinq_2yrs"].fillna(0)
    score = score + np.select([delinq == 0, delinq == 1, delinq == 2], [0, 8, 14], default=20)
    util = df["revol_util"].fillna(df["revol_util"].median())
    score = score + np.select([util < 30, util < 60, util < 80], [0, 4, 8], default=12)
    inq = df["inq_last_6mths"].fillna(0)
    score = score + np.select([inq == 0, inq <= 2], [0, 4], default=8)
    return pd.Series(score, index=df.index).clip(0, 100).round().astype(int)


def rule_pd_map(train, prior_strength=150.0):
    """Empirical PD per score with Bayesian shrinkage to the training prior."""
    prior = train[TARGET].mean()
    g = train.groupby("rule_score")[TARGET].agg(["size", "sum"])
    smooth = (g["sum"] + prior * prior_strength) / (g["size"] + prior_strength)
    grid = np.arange(0, 101)
    vals = smooth.reindex(grid).interpolate(limit_direction="both").values
    return {"grid": grid.tolist(), "pd": vals.tolist(), "prior": float(prior)}


def apply_rule_pd(score, mapping):
    return np.interp(score, mapping["grid"], mapping["pd"])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(C.RANDOM_STATE)
    df = pd.read_parquet(C.DATA_PROCESSED / "loans_clean.parquet")
    df["is_default"] = df["is_default"].astype(int)
    outcomes = pd.read_parquet(C.DATA_PROCESSED / "outcomes.parquet")

    # Feature availability (this public extract has no FICO fields and some
    # post-2014 columns are entirely empty; drop those rather than impute).
    numeric = [c for c in C.NUMERIC_FEATURES if c in df.columns and df[c].notna().any()]
    cat = [c for c in C.CATEGORICAL_FEATURES if c in df.columns and df[c].notna().any()]
    features = numeric + cat

    train = df[df["issue_year"] <= C.TRAIN_END_YEAR].copy()
    valid = df[df["issue_year"] == C.VALID_YEAR].copy()
    test = df[df["issue_year"].between(C.TEST_START_YEAR, C.TEST_END_YEAR)].copy()
    print(f"train={len(train):,} ({train[TARGET].mean():.2%})  valid={len(valid):,} ({valid[TARGET].mean():.2%})  test={len(test):,} ({test[TARGET].mean():.2%})")

    # Stable category order across splits
    for c in cat:
        levels = sorted(df[c].astype(str).unique())
        for part in (train, valid, test):
            part[c] = pd.Categorical(part[c].astype(str), categories=levels)

    # ---------------- rule baseline --------------------------------------
    for part in (train, valid, test):
        part["rule_score"] = rule_score(part)
    mapping = rule_pd_map(train)
    for part in (train, valid, test):
        part["pd_rule_raw"] = apply_rule_pd(part["rule_score"], mapping)
    rule_cal = platt_fit(valid["pd_rule_raw"], valid[TARGET])
    for part in (train, valid, test):
        part["pd_rule"] = platt_apply(rule_cal, part["pd_rule_raw"])

    # ---------------- LightGBM -------------------------------------------
    lgb_params = dict(
        objective="binary", metric="auc", learning_rate=0.03, n_estimators=3000,
        num_leaves=31, min_child_samples=100, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0,
        scale_pos_weight=(train[TARGET] == 0).sum() / (train[TARGET] == 1).sum(),
        random_state=C.RANDOM_STATE, n_jobs=-1, verbose=-1,
    )
    lgb_model = lgb.LGBMClassifier(**lgb_params)
    lgb_model.fit(
        train[features], train[TARGET],
        eval_set=[(valid[features], valid[TARGET])], eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        categorical_feature=cat,
    )
    print("LightGBM best iteration:", lgb_model.best_iteration_)

    # ---------------- XGBoost --------------------------------------------
    xgb_model = xgb.XGBClassifier(
        n_estimators=3000, learning_rate=0.03, max_depth=5, min_child_weight=20,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, gamma=0.0,
        objective="binary:logistic", eval_metric="auc", tree_method="hist",
        scale_pos_weight=(train[TARGET] == 0).sum() / (train[TARGET] == 1).sum(),
        random_state=C.RANDOM_STATE, n_jobs=-1, enable_categorical=True,
        early_stopping_rounds=100, verbosity=0,
    )
    xgb_model.fit(train[features], train[TARGET], eval_set=[(valid[features], valid[TARGET])], verbose=False)
    print("XGBoost best iteration:", xgb_model.best_iteration)

    for part in (train, valid, test):
        part["pd_lgbm_raw"] = lgb_model.predict_proba(part[features])[:, 1]
        part["pd_xgb_raw"] = xgb_model.predict_proba(part[features])[:, 1]

    lgb_cal = platt_fit(valid["pd_lgbm_raw"], valid[TARGET])
    xgb_cal = platt_fit(valid["pd_xgb_raw"], valid[TARGET])
    for part in (train, valid, test):
        part["pd_lgbm"] = platt_apply(lgb_cal, part["pd_lgbm_raw"])
        part["pd_xgb"] = platt_apply(xgb_cal, part["pd_xgb_raw"])

    pd_cols = {"Rule-based": "pd_rule", "LightGBM": "pd_lgbm", "XGBoost": "pd_xgb"}

    # ---------------- model comparison -----------------------------------
    rows, curves = [], {}
    for label, col in pd_cols.items():
        for split_name, part in [("validation (2011)", valid), ("test (2012)", test)]:
            m = metrics(part[TARGET], part[col])
            m.update({"model": label, "split": split_name})
            rows.append(m)
        curves[label] = {
            "y": test[TARGET].values,
            "p": test[col].values,
        }
    comparison = pd.DataFrame(rows)[
        ["model", "split", "n", "defaults", "default_rate", "roc_auc", "pr_auc", "brier",
         "log_loss", "ks", "precision_top30", "recall_top30", "lift_top30"]
    ]
    comparison.to_csv(C.TABLES / "model_comparison.csv", index=False)
    print(comparison.round(4).to_string(index=False))

    # ---------------- ROC / PR curves ------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for label, d in curves.items():
        fpr, tpr, _ = roc_curve(d["y"], d["p"])
        axes[0].plot(fpr, tpr, color=MODEL_COLORS[label], lw=1.8,
                     label=f"{label} (AUC={roc_auc_score(d['y'], d['p']):.3f})")
        prec, rec, _ = precision_recall_curve(d["y"], d["p"])
        axes[1].plot(rec, prec, color=MODEL_COLORS[label], lw=1.8,
                     label=f"{label} (AP={average_precision_score(d['y'], d['p']):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(title="ROC curve - hold-out 2012", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].axhline(test[TARGET].mean(), color="k", ls="--", lw=0.8, label="Base default rate")
    axes[1].set(title="Precision-recall curve - hold-out 2012", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    savefig(fig, "09_roc_pr_curves.png")

    # ---------------- decile lift ----------------------------------------
    deciles = pd.concat([decile_table(test[TARGET], test[col], label) for label, col in pd_cols.items()])
    deciles.to_csv(C.TABLES / "decile_lift.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for label, col in pd_cols.items():
        d = deciles[deciles["model"] == label]
        axes[0].plot(d["decile"], d["default_rate"] * 100, marker="o", color=MODEL_COLORS[label], label=label)
        axes[1].plot(d["decile"], d["cumulative_capture"] * 100, marker="o", color=MODEL_COLORS[label], label=label)
    axes[0].axhline(test[TARGET].mean() * 100, color="k", ls="--", lw=0.8, label="Portfolio default rate")
    axes[0].set(title="Default rate by predicted-risk decile", xlabel="Decile (D1 = lowest risk)", ylabel="Default rate (%)")
    axes[1].set(title="Share of all defaults captured", xlabel="Deciles D1-D10 (highest risk at D10)", ylabel="Cumulative defaults captured (%)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "10_decile_lift.png")

    # ---------------- calibration ----------------------------------------
    cal_tables = pd.concat([calibration_table(test[TARGET], test[col], label) for label, col in pd_cols.items()])
    cal_tables.to_csv(C.TABLES / "calibration_table.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Perfect calibration")
    for label, col in pd_cols.items():
        frac_pos, mean_pred = calibration_curve(test[TARGET], test[col], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", color=MODEL_COLORS[label],
                label=f"{label} (Brier={brier_score_loss(test[TARGET], test[col]):.4f})")
    ax.set(title="Calibration on hold-out 2012", xlabel="Predicted probability of default", ylabel="Observed default rate")
    ax.legend(fontsize=8)
    savefig(fig, "11_calibration.png")

    # ---------------- loss given default & cash-flow timing ----------------
    def outcome_stats(ids):
        d = outcomes[outcomes["id"].isin(ids)].copy()
        lpd = pd.to_datetime(d["last_pymnt_d"], format="%b-%y", errors="coerce")
        lpd = lpd.fillna(pd.to_datetime(d["last_pymnt_d"], format="%b-%Y", errors="coerce"))
        sched_int = (d["installment"] * d["term_months"] - d["loan_amnt"]).clip(lower=1)
        int_share = (d["total_rec_int"] / sched_int).clip(0, 1)
        months = (lpd - d["issue_d"]).dt.days / 30.44
        term_share = (months / d["term_months"]).clip(0, 1)
        rep, dfl = d[d["is_default"] == 0], d[d["is_default"] == 1]
        return {
            "n": int(len(d)),
            "default_rate": float(d["is_default"].mean()),
            "lgd_mean": float(dfl["lgd"].mean()),
            "lgd_median": float(dfl["lgd"].median()),
            "lgd_loan_weighted": float((dfl["lgd"] * dfl["loan_amnt"]).sum() / dfl["loan_amnt"].sum()),
            "recovery_rate": float(1 - dfl["lgd"].mean()),
            "repaid_interest_share": float(int_share[d["is_default"] == 0].mean()),
            "repaid_term_share": float(term_share[d["is_default"] == 0].mean()),
            "default_interest_share": float(int_share[d["is_default"] == 1].mean()),
            "default_term_share": float(term_share[d["is_default"] == 1].mean()),
            "months_to_default": float(months[d["is_default"] == 1].mean()),
        }

    lgd_train = outcome_stats(set(train["id"]))
    lgd_valid = outcome_stats(set(valid["id"]))
    lgd_test_actual = outcome_stats(set(test["id"]))  # reporting only - never used for decisions
    lgd_table = pd.DataFrame([
        {"split": "train <=2010", **lgd_train},
        {"split": "validation 2011", **lgd_valid},
        {"split": "test 2012 (actual, not used)", **lgd_test_actual},
    ])
    lgd_table.to_csv(C.TABLES / "lgd_summary.csv", index=False)
    # Forward-looking assumptions come from the validation vintage (the most
    # recent fully-seasoned vintage immediately before the test period).
    LGD = lgd_valid["lgd_mean"]
    REP_INT = lgd_valid["repaid_interest_share"]
    REP_TERM = lgd_valid["repaid_term_share"]
    DEF_INT = lgd_valid["default_interest_share"]
    DEF_TERM = lgd_valid["default_term_share"]
    print(f"LGD (validation)={LGD:.3f}  repaid: {REP_INT:.3f} of scheduled interest over {REP_TERM:.3f} of term"
          f"  default: {DEF_INT:.3f} of interest over {DEF_TERM:.3f} of term")

    # ---------------- expected credit loss & thresholding ----------------
    test = test.merge(outcomes[["id", "lgd", "total_pymnt", "last_pymnt_d"]], on="id", how="left")
    lpd = pd.to_datetime(test["last_pymnt_d"], format="%b-%y", errors="coerce")
    lpd = lpd.fillna(pd.to_datetime(test["last_pymnt_d"], format="%b-%Y", errors="coerce"))
    test["months_held"] = ((lpd - test["issue_d"]).dt.days / 30.44).clip(0, test["term_months"])
    test["ead"] = test["loan_amnt"]
    test["interest_income"] = (test["installment"] * test["term_months"] - test["loan_amnt"]).clip(lower=0)
    all_in_rate = FUNDING_RATE + SERVICING_RATE
    test["funding_cost"] = FUNDING_RATE * test["loan_amnt"] * test["term_months"] / 12
    test["servicing_cost"] = SERVICING_RATE * test["loan_amnt"] * test["term_months"] / 12
    test["realised_net"] = (
        test["total_pymnt"] - test["loan_amnt"]
        - all_in_rate * test["loan_amnt"] * test["months_held"] / 12
    )

    def profit_components(lgd=LGD, funding=FUNDING_RATE):
        """Per-loan profit if repaid and if defaulted.

        Repaid loans prepay at different speeds; both interest and the funding /
        servicing costs are scaled by the observed holding period of the
        validation vintage.
        """
        ead, interest = test["ead"], test["interest_income"]
        profit_repaid = (
            REP_INT * interest
            - (funding + SERVICING_RATE) * ead * (REP_TERM * test["term_months"] / 12)
        )
        profit_default = (
            DEF_INT * interest
            - (funding + SERVICING_RATE) * ead * (DEF_TERM * test["term_months"] / 12)
            - lgd * ead
        )
        return profit_repaid, profit_default

    def economics(pd_col, lgd=LGD, funding=FUNDING_RATE):
        """Expected P&L per loan and expected loss under given assumptions."""
        pd_ = test[pd_col].clip(0, 1)
        ead = test["ead"]
        profit_repaid, profit_default = profit_components(lgd=lgd, funding=funding)
        exp_profit = (1 - pd_) * profit_repaid + pd_ * profit_default
        el = pd_ * lgd * ead
        return pd_, el, exp_profit

    threshold_rows, strategy_rows = [], []
    t_grid = np.round(np.arange(0.01, 0.61, 0.005), 4)
    for label, col in pd_cols.items():
        pd_, el, exp_profit = economics(col)
        for t in t_grid:
            appr = pd_ <= t
            n_appr = int(appr.sum())
            exposure = float(test.loc[appr, "ead"].sum())
            loss = float(el[appr].sum())
            threshold_rows.append({
                "model": label, "threshold": t, "approved": n_appr,
                "approval_rate": n_appr / len(test),
                "exposure_approved": exposure,
                "expected_loss": loss,
                "expected_loss_rate": loss / exposure if exposure else np.nan,
                "expected_profit": float(exp_profit[appr].sum()),
                "expected_profit_per_loan": float(exp_profit[appr].mean()) if n_appr else np.nan,
                "realised_default_rate_approved": float(test.loc[appr, TARGET].mean()) if n_appr else np.nan,
                "realised_net": float(test.loc[appr, "realised_net"].sum()),
                "defaults_declined_share": float(test.loc[~appr, TARGET].sum() / test[TARGET].sum()) if (~appr).any() else 0.0,
            })
    thresholds = pd.DataFrame(threshold_rows)
    thresholds.to_csv(C.TABLES / "threshold_analysis.csv", index=False)

    # Policy thresholds from the LightGBM score distribution
    lgb_thr = thresholds[thresholds["model"] == "LightGBM"]
    lgb_pd, lgb_el, lgb_profit = economics("pd_lgbm")
    t_star = float(lgb_thr.loc[lgb_thr["expected_profit"].idxmax(), "threshold"])  # unconstrained profit max
    # Volume-constrained policies: approve the lowest-risk x% of applicants
    t_policy = float(lgb_pd.quantile(0.70))   # 70% auto-approval, minimum expected loss for that volume
    t_p85 = float(lgb_pd.quantile(0.85))
    # Per-loan break-even PD: expected profit = 0 using the same P&L as `economics`.
    profit_repaid, profit_default = profit_components()
    breakeven_pd = (profit_repaid / (profit_repaid - profit_default)).clip(0, 1)
    test["breakeven_pd"] = breakeven_pd

    # Risk-appetite policies: highest volume that keeps expected-loss rate under a cap
    appetite_rows = []
    for cap in [0.04, 0.05, 0.06, 0.07, 0.08]:
        cand = lgb_thr[lgb_thr["expected_loss_rate"] <= cap]
        row = {"el_rate_cap": cap}
        if len(cand):
            t_cap = float(cand["threshold"].max())
            sel = lgb_pd <= t_cap
            row.update({
                "threshold": t_cap,
                "approval_rate": float(sel.mean()),
                "expected_loss_rate": float(lgb_el[sel].sum() / test.loc[sel, "ead"].sum()),
                "expected_profit": float(lgb_profit[sel].sum()),
                "realised_default_rate_approved": float(test.loc[sel, TARGET].mean()),
            })
        appetite_rows.append(row)
    appetite = pd.DataFrame(appetite_rows)
    appetite.to_csv(C.TABLES / "risk_appetite_policies.csv", index=False)

    # Strategies (LightGBM scoring)
    approve_all_el = float(lgb_el.sum())
    approve_all_profit = float(lgb_profit.sum())
    cap6 = appetite.loc[appetite["el_rate_cap"] == 0.06].iloc[0]
    cap6_mask = lgb_pd <= cap6["threshold"]
    for name, desc, appr_mask, review_mask in [
        ("Approve all", "No risk screening; price covers expected loss on average",
         pd.Series(True, index=test.index), pd.Series(False, index=test.index)),
        ("Approve if PD < break-even PD", "Loan-level economics: approve only when expected profit is positive",
         lgb_pd <= test["breakeven_pd"], pd.Series(False, index=test.index)),
        (f"Approve bottom 85% (PD <= {t_p85:.1%})", "Moderate risk appetite; keeps most origination volume",
         lgb_pd <= t_p85, pd.Series(False, index=test.index)),
        (f"Approve bottom 70% (PD <= {t_policy:.1%})", "Loss-minimising policy that keeps 70% approval",
         lgb_pd <= t_policy, pd.Series(False, index=test.index)),
        (f"Risk-appetite cap: EL rate <= 6% (PD <= {cap6['threshold']:.1%})",
         "Grow volume while holding expected loss rate under a 6% cap",
         cap6_mask, pd.Series(False, index=test.index)),
        (f"Three-tier: approve <{t_policy:.1%}, review {t_policy:.1%}-{t_p85:.1%}, decline above",
         "Automated approval, manual review band, automated decline",
         lgb_pd <= t_policy, (lgb_pd > t_policy) & (lgb_pd <= t_p85)),
    ]:
        n_appr = int(appr_mask.sum())
        n_rev = int(review_mask.sum())
        exposure = float(test.loc[appr_mask, "ead"].sum())
        strategy_rows.append({
            "strategy": name, "description": desc,
            "approval_rate": n_appr / len(test),
            "review_rate": n_rev / len(test),
            "decline_rate": 1 - (n_appr + n_rev) / len(test),
            "exposure_approved": exposure,
            "expected_loss": float(lgb_el[appr_mask].sum()),
            "expected_loss_rate": float(lgb_el[appr_mask].sum() / exposure) if exposure else np.nan,
            "expected_loss_reduction_vs_approve_all": 1 - float(lgb_el[appr_mask].sum()) / approve_all_el,
            "expected_profit": float(lgb_profit[appr_mask].sum()),
            "expected_profit_gain_vs_approve_all": float(lgb_profit[appr_mask].sum()) - approve_all_profit,
            "review_expected_loss": float(lgb_el[review_mask].sum()),
            "review_default_rate": float(test.loc[review_mask, TARGET].mean()) if n_rev else np.nan,
            "realised_default_rate_approved": float(test.loc[appr_mask, TARGET].mean()) if n_appr else np.nan,
            "realised_net": float(test.loc[appr_mask, "realised_net"].sum()),
            "defaults_declined_share": float(test.loc[~(appr_mask | review_mask), TARGET].sum() / test[TARGET].sum()),
        })
    strategies = pd.DataFrame(strategy_rows)
    strategies.to_csv(C.TABLES / "strategy_comparison.csv", index=False)
    print(strategies[["strategy", "approval_rate", "expected_loss", "expected_loss_rate", "expected_profit", "realised_default_rate_approved"]].round(3).to_string(index=False))

    # Break-even PD policy (per-loan economics)
    be = test["breakeven_pd"]
    be_sensitivity = pd.DataFrame([
        {"policy": "Approve if PD < break-even", "approval_rate": float((lgb_pd < be).mean()),
         "expected_loss": float(lgb_el[lgb_pd < be].sum()),
         "expected_profit": float(lgb_profit[lgb_pd < be].sum())},
        {"policy": "Approve if PD < 0.8 x break-even", "approval_rate": float((lgb_pd < 0.8 * be).mean()),
         "expected_loss": float(lgb_el[lgb_pd < 0.8 * be].sum()),
         "expected_profit": float(lgb_profit[lgb_pd < 0.8 * be].sum())},
        {"policy": "Approve if PD < 0.6 x break-even", "approval_rate": float((lgb_pd < 0.6 * be).mean()),
         "expected_loss": float(lgb_el[lgb_pd < 0.6 * be].sum()),
         "expected_profit": float(lgb_profit[lgb_pd < 0.6 * be].sum())},
    ])
    be_sensitivity.to_csv(C.TABLES / "breakeven_policy_sensitivity.csv", index=False)

    # Robustness of the 70%-volume policy to LGD and funding assumptions
    sens_rows = []
    for lgd_v in [0.55, 0.65, 0.75, 0.85]:
        for fr in [0.015, 0.025, 0.040]:
            _, el_v, pf_v = economics("pd_lgbm", lgd=lgd_v, funding=fr)
            sel = lgb_pd <= t_policy
            sens_rows.append({
                "lgd": lgd_v, "funding_rate": fr, "threshold": t_policy,
                "approval_rate": float(sel.mean()),
                "expected_loss": float(el_v[sel].sum()),
                "expected_loss_rate": float(el_v[sel].sum() / test.loc[sel, "ead"].sum()),
                "expected_profit": float(pf_v[sel].sum()),
            })
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(C.TABLES / "ecl_sensitivity.csv", index=False)

    # Threshold figures
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for label in ["Rule-based", "LightGBM", "XGBoost"]:
        t = thresholds[thresholds["model"] == label]
        axes[0].plot(t["threshold"] * 100, t["expected_loss_rate"] * 100, color=MODEL_COLORS[label], label=label)
        axes[1].plot(t["threshold"] * 100, t["expected_profit"] / 1e6, color=MODEL_COLORS[label], label=label)
    for ax in axes:
        for x, txt in [(t_policy, "70% volume"), (t_p85, "85% volume")]:
            ax.axvline(x * 100, color="k", ls="--", lw=0.8)
        ax.legend(fontsize=8)
    axes[0].set(title="Expected loss rate vs approval cut-off", xlabel="Decline above PD threshold (%)", ylabel="Expected loss (% of exposure)")
    axes[1].set(title="Expected profit vs approval cut-off", xlabel="Decline above PD threshold (%)", ylabel="Expected profit (USD m)")
    axes[1].annotate("70% volume", xy=(t_policy * 100, axes[1].get_ylim()[0]), xytext=(3, 3),
                     textcoords="offset points", fontsize=7)
    axes[1].annotate("85% volume", xy=(t_p85 * 100, axes[1].get_ylim()[0]), xytext=(3, 12),
                     textcoords="offset points", fontsize=7)
    fig.tight_layout()
    savefig(fig, "12_threshold_tradeoff.png")

    # ---------------- segments & fairness --------------------------------
    test["income_quintile"] = pd.qcut(test["annual_inc"], 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
    segments = []
    for col, name in [("grade", "grade"), ("income_quintile", "income_quintile"), ("purpose", "purpose")]:
        tmp = test.copy()
        tmp["segment"] = tmp[col].astype(str)
        tmp["segment_type"] = name
        segments.append(segment_metrics(tmp, "LightGBM", "pd_lgbm", t_policy))
    segment_table = pd.concat(segments, ignore_index=True)
    segment_table.to_csv(C.TABLES / "segment_performance.csv", index=False)

    # Fairness: approval / error rates by income quintile at the recommended cut-off
    fair = []
    for q, g in test.groupby("income_quintile", observed=True):
        appr = g["pd_lgbm"] <= t_policy
        fair.append({
            "income_quintile": str(q), "n": len(g),
            "default_rate": float(g[TARGET].mean()),
            "approval_rate": float(appr.mean()),
            "bad_rate_approved": float(g.loc[appr, TARGET].mean()) if appr.any() else np.nan,
            "default_capture_rate": float(g.loc[~appr, TARGET].sum() / max(g[TARGET].sum(), 1)),
        })
    fairness = pd.DataFrame(fair)
    fairness["approval_rate_vs_lowest"] = fairness["approval_rate"] / fairness["approval_rate"].iloc[0]
    fairness.to_csv(C.TABLES / "fairness_income.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(fairness["income_quintile"], fairness["approval_rate"] * 100, color="#4C72B0")
    axes[0].set(title=f"Approval rate by income quintile (cut-off {t_policy:.1%})", ylabel="Approval rate (%)")
    axes[1].bar(fairness["income_quintile"], fairness["default_capture_rate"] * 100, color="#D1495B")
    axes[1].set(title="Share of defaults declined by income quintile", ylabel="Defaults declined (%)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    savefig(fig, "13_fairness_income.png")

    # Segment performance figure
    grade_seg = segment_table[segment_table["segment_type"] == "grade"].sort_values("segment")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(grade_seg["segment"], grade_seg["default_rate"] * 100, color="#D1495B", alpha=0.85, label="Actual")
    axes[0].plot(grade_seg["segment"], grade_seg["avg_pd"] * 100, color="#2E86AB", marker="o", label="Avg predicted PD")
    axes[0].set_title("Observed vs predicted default rate by grade"); axes[0].set_ylabel("Default rate (%)")
    axes[1].bar(grade_seg["segment"], grade_seg["roc_auc"], color="#4C72B0")
    axes[1].axhline(0.5, color="k", ls="--", lw=0.8)
    axes[1].set_title("Model ROC-AUC by grade"); axes[1].set_ylabel("ROC-AUC"); axes[1].set_ylim(0.5, 1.0)
    for ax in axes:
        ax.legend(fontsize=8) if ax is axes[0] else None
    fig.tight_layout()
    savefig(fig, "14_segment_performance.png")

    # ---------------- SHAP ------------------------------------------------
    sample_n = min(5000, len(test))
    idx = rng.choice(test.index.values, size=sample_n, replace=False)
    X_sample = test.loc[idx, features].copy()
    explainer = shap.TreeExplainer(lgb_model)
    sv = explainer.shap_values(X_sample)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]

    imp = pd.DataFrame({"feature": features, "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
    imp["rank"] = range(1, len(imp) + 1)
    imp.to_csv(C.TABLES / "shap_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    top = imp.head(18).iloc[::-1]
    ax.barh(top["feature"].str.replace("_", " "), top["mean_abs_shap"], color="#2E86AB")
    ax.set(title="SHAP feature importance (hold-out 2012)", xlabel="Mean |SHAP value| (log-odds)")
    savefig(fig, "15_shap_importance.png")

    plt.figure(figsize=(8.5, 7))
    shap.summary_plot(sv, X_sample, feature_names=features, max_display=15, show=False, plot_size=None)
    plt.title("SHAP value distribution - LightGBM, hold-out 2012")
    plt.tight_layout()
    savefig(plt.gcf(), "16_shap_beeswarm.png")

    # dependence for the two strongest features
    top2 = imp["feature"].head(2).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, feat in zip(axes, top2):
        vals = X_sample[feat]
        if str(vals.dtype) == "category":
            vals = vals.cat.codes
        ax.scatter(vals, sv[:, features.index(feat)], s=6, alpha=0.35, color="#4C72B0")
        ax.set(title=f"SHAP dependence: {feat.replace('_', ' ')}", xlabel=feat, ylabel="SHAP value (log-odds)")
    fig.tight_layout()
    savefig(fig, "17_shap_dependence.png")

    # ---------------- persistence & metrics json --------------------------
    joblib.dump({"lgbm": lgb_cal, "xgb": xgb_cal, "rule": rule_cal}, C.MODELS / "calibrators.joblib")
    lgb_model.booster_.save_model(str(C.MODELS / "lightgbm.txt"))
    xgb_model.save_model(C.MODELS / "xgboost.json")
    with open(C.MODELS / "rule_mapping.json", "w") as f:
        json.dump({"mapping": mapping, "lgd": LGD,
                   "threshold_70pct_volume": t_policy, "threshold_85pct_volume": t_p85,
                   "repaid_interest_share": REP_INT, "repaid_term_share": REP_TERM,
                   "default_interest_share": DEF_INT, "default_term_share": DEF_TERM,
                   "features": features, "breakeven_pd": "computed per loan"},
                  f, indent=2)
    test[["id", "issue_year", "is_default", "loan_amnt", "int_rate", "grade", "purpose",
          "annual_inc", "pd_rule", "pd_lgbm", "pd_xgb", "ead", "interest_income",
          "funding_cost", "servicing_cost", "breakeven_pd"]].to_parquet(
        C.DATA_PROCESSED / "test_predictions.parquet", index=False)

    metrics_out = {
        "dataset": {
            "rows": int(len(df)), "defaults": int(df[TARGET].sum()), "default_rate": float(df[TARGET].mean()),
            "train_rows": int(len(train)), "valid_rows": int(len(valid)), "test_rows": int(len(test)),
            "train_years": f"<= {C.TRAIN_END_YEAR}", "validation_year": C.VALID_YEAR,
            "test_year": C.TEST_START_YEAR, "snapshot_date": C.SNAPSHOT_DATE,
            "features": len(features), "categorical_features": cat,
        },
        "lgd": lgd_table.to_dict(orient="records"),
        "economics_assumptions": {"funding_rate": FUNDING_RATE, "servicing_rate": SERVICING_RATE,
                                  "ead_proxy": "original loan amount",
                                  "interest": "installment*term - principal (scheduled)",
                                  "repaid_interest_share": REP_INT,
                                  "repaid_term_share": REP_TERM,
                                  "default_interest_share": DEF_INT,
                                  "default_term_share": DEF_TERM},
        "thresholds": {
            "profit_max_cutoff_grid": t_star,
            "profit_max_approval_rate": float((lgb_pd <= t_star).mean()),
            "recommended_70pct_volume": t_policy,
            "moderate_85pct_volume": t_p85,
            "breakeven_rule_approval_rate": float((lgb_pd <= test["breakeven_pd"]).mean()),
            "breakeven_rule_expected_profit": float(lgb_profit[lgb_pd <= test["breakeven_pd"]].sum()),
            "approve_all_expected_profit": approve_all_profit,
            "approve_all_expected_loss": approve_all_el,
        },
        "comparison": comparison.to_dict(orient="records"),
    }
    with open(C.MODELS / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2, default=float)

    print(f"\nProfit-max cut-off={t_star:.3f} (approval {metrics_out['thresholds']['profit_max_approval_rate']:.1%})")
    print(f"70%-volume cut-off={t_policy:.3f}   85%-volume cut-off={t_p85:.3f}")
    print("\nTop SHAP features:\n", imp.head(10).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

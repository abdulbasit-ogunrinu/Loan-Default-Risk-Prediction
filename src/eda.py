"""Exploratory credit-risk analysis on the cleaned LendingClub sample."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 130, "axes.titlesize": 12, "axes.titleweight": "bold"})
PALETTE = {"repaid": "#2E86AB", "default": "#D1495B"}


def savefig(fig, name):
    path = C.FIGURES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figure ->", path.name)


def rate_table(df, col, min_n=200):
    t = (
        df.groupby(col, observed=True)
        .agg(loans=("is_default", "size"), defaults=("is_default", "sum"), default_rate=("is_default", "mean"))
        .query("loans >= @min_n")
        .sort_values("default_rate", ascending=False)
    )
    return t


def main():
    df = pd.read_parquet(C.DATA_PROCESSED / "loans_clean.parquet")
    df["is_default"] = df["is_default"].astype(int)
    overall = df["is_default"].mean()
    print(f"rows={len(df):,}  overall default rate={overall:.4%}")

    meta = pd.DataFrame(
        {
            "metric": ["loans", "defaults", "default_rate", "median_loan_amnt", "median_annual_inc",
                       "median_dti", "median_int_rate", "weighted_avg_int_rate"],
            "value": [len(df), int(df["is_default"].sum()), round(overall, 5),
                      df["loan_amnt"].median(), df["annual_inc"].median(), df["dti"].median(),
                      df["int_rate"].median(), round((df["int_rate"] * df["loan_amnt"]).sum() / df["loan_amnt"].sum(), 3)],
        }
    )
    meta.to_csv(C.TABLES / "eda_overall.csv", index=False)

    # ---------------- default rate by year -------------------------------
    by_year = df.groupby("issue_year").agg(
        loans=("is_default", "size"), defaults=("is_default", "sum"), default_rate=("is_default", "mean"),
        avg_int_rate=("int_rate", "mean"), avg_loan=("loan_amnt", "mean"),
    )
    by_year.to_csv(C.TABLES / "eda_by_year.csv")
    fig, ax1 = plt.subplots(figsize=(9, 4.6))
    ax1.bar(by_year.index.astype(str), by_year["default_rate"] * 100, color="#4C72B0", alpha=0.85, label="Default rate")
    ax1.set_ylabel("Default rate (%)")
    ax1.set_xlabel("Loan issue year (vintage)")
    ax1.set_title("Default rate by loan vintage")
    ax2 = ax1.twinx()
    ax2.plot(by_year.index.astype(str), by_year["avg_int_rate"], color="#C44E52", marker="o", label="Avg interest rate")
    ax2.set_ylabel("Average interest rate (%)")
    ax1.legend(loc="upper left"); ax2.legend(loc="upper right")
    savefig(fig, "01_default_rate_by_vintage.png")

    # ---------------- default rate by grade ------------------------------
    by_grade = df.groupby("grade", observed=True).agg(
        loans=("is_default", "size"), default_rate=("is_default", "mean"), avg_int_rate=("int_rate", "mean")
    ).reindex(list("ABCDEFG"))
    by_grade.to_csv(C.TABLES / "eda_by_grade.csv")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bars = ax.bar(by_grade.index, by_grade["default_rate"] * 100, color=sns.color_palette("RdYlGn_r", 7))
    ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=8)
    ax.set_title("Default rate by LendingClub grade")
    ax.set_xlabel("Grade (A = lowest risk)"); ax.set_ylabel("Default rate (%)")
    savefig(fig, "02_default_rate_by_grade.png")

    # grade x term
    gt = df.pivot_table(index="grade", columns="term", values="is_default", aggfunc="mean", observed=True).reindex(list("ABCDEFG"))
    gt.to_csv(C.TABLES / "eda_grade_term.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    sns.heatmap(gt * 100, annot=True, fmt=".1f", cmap="Reds", ax=ax, cbar_kws={"label": "Default rate (%)"})
    ax.set_title("Default rate (%) by grade and loan term")
    ax.set_xlabel(""); ax.set_ylabel("Grade")
    savefig(fig, "03_grade_term_heatmap.png")

    # ---------------- distributions --------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    specs = [
        ("annual_inc", "Annual income (USD)", True, (0, 400_000)),
        ("loan_amnt", "Loan amount (USD)", False, None),
        ("dti", "Debt-to-income ratio", False, (0, 50)),
        ("int_rate", "Interest rate (%)", False, (0, 30)),
        ("revol_util", "Revolving utilisation (%)", False, (0, 110)),
        ("credit_history_years", "Credit history (years)", False, (0, 40)),
    ]
    for ax, (col, label, logx, lim) in zip(axes.ravel(), specs):
        for val, name, color in [(0, "repaid", PALETTE["repaid"]), (1, "default", PALETTE["default"])]:
            s = df.loc[df["is_default"] == val, col].dropna()
            if logx:
                s = np.log10(s.clip(lower=1000))
            ax.hist(s, bins=45, density=True, alpha=0.45, color=color, label=name)
        ax.set_title(label)
        if logx:
            ax.set_xlabel("log10(annual income)")
        elif lim:
            ax.set_xlim(*lim)
        if ax is axes.ravel()[0]:
            ax.legend()
    fig.suptitle("Origination characteristics: repaid vs defaulted", fontweight="bold")
    fig.tight_layout()
    savefig(fig, "04_distributions_by_outcome.png")

    # ---------------- purpose --------------------------------------------
    tp = rate_table(df, "purpose", min_n=500).sort_values("default_rate")
    tp.to_csv(C.TABLES / "eda_by_purpose.csv")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh(tp.index.str.replace("_", " ").str.title(), tp["default_rate"] * 100, color="#4C72B0")
    ax.axvline(overall * 100, color="#C44E52", ls="--", lw=1.2, label=f"Portfolio avg {overall:.1%}")
    ax.set_xlabel("Default rate (%)"); ax.set_title("Default rate by loan purpose")
    ax.legend(loc="lower right")
    savefig(fig, "05_default_rate_by_purpose.png")

    # ---------------- income & DTI buckets -------------------------------
    df["income_quintile"] = pd.qcut(df["annual_inc"], 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
    income = df.groupby("income_quintile", observed=True)["is_default"].agg(["size", "mean"])
    income.to_csv(C.TABLES / "eda_by_income_quintile.csv")

    df["dti_band"] = pd.cut(df["dti"], [-1, 10, 20, 30, 40, 100], labels=["<10", "10-20", "20-30", "30-40", "40+"])
    dti = df.groupby("dti_band", observed=True)["is_default"].agg(["size", "mean"])
    dti.to_csv(C.TABLES / "eda_by_dti_band.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].bar(income.index.astype(str), income["mean"] * 100, color="#4C72B0")
    axes[0].axhline(overall * 100, color="#C44E52", ls="--")
    axes[0].set_title("Default rate by income quintile"); axes[0].set_ylabel("Default rate (%)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[1].bar(dti.index.astype(str), dti["mean"] * 100, color="#55A868")
    axes[1].axhline(overall * 100, color="#C44E52", ls="--")
    axes[1].set_title("Default rate by DTI band"); axes[1].set_xlabel("DTI (%)")
    fig.tight_layout()
    savefig(fig, "06_default_rate_income_dti.png")

    # ---------------- numeric associations -------------------------------
    num_cols = [c for c in C.NUMERIC_FEATURES if c in df.columns and df[c].notna().mean() > 0.5]
    corr = (
        df[num_cols + ["is_default"]].corr(numeric_only=True)["is_default"]
        .drop("is_default").sort_values(key=lambda s: s.abs(), ascending=False)
    )
    corr.rename_axis("feature").to_csv(C.TABLES / "eda_numeric_correlation.csv", header=["correlation"])
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    top = corr.head(15).iloc[::-1]
    colors = ["#D1495B" if v > 0 else "#2E86AB" for v in top.values]
    ax.barh([c.replace("_", " ") for c in top.index], top.values, color=colors)
    ax.set_title("Correlation with default (top 15 numeric features)")
    ax.set_xlabel("Point-biserial correlation")
    savefig(fig, "07_numeric_correlations.png")

    # ---------------- vintage stability of grade mix ----------------------
    mix = df.pivot_table(index="issue_year", columns="grade", values="is_default", aggfunc="size", observed=True, fill_value=0)
    mix_share = mix.div(mix.sum(axis=1), axis=0)
    mix_share.to_csv(C.TABLES / "eda_grade_mix_by_year.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    mix_share.plot(kind="area", stacked=True, ax=ax, colormap="RdYlGn_r", alpha=0.9)
    ax.set_title("Grade mix by vintage (share of loans)")
    ax.set_ylabel("Share of loans"); ax.set_xlabel("Issue year")
    ax.legend(title="Grade", ncol=7, loc="lower center", fontsize=7, frameon=False)
    savefig(fig, "08_grade_mix_by_vintage.png")

    # summary printout
    print(by_grade.round(3).to_string())
    print("\nTop purposes by default rate:\n", tp.head(6).round(3).to_string())
    print("\nTop correlations:\n", corr.head(8).round(3).to_string())


if __name__ == "__main__":
    main()

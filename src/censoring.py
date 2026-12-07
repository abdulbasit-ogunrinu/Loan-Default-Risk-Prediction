"""Quantify outcome censoring by vintage.

The extract is a snapshot taken around Jan-2016.  Recent vintages are only
partially resolved, and resolved-but-unseasoned loans over-represent early
defaults and early prepayments.  This script produces the evidence behind the
seasoning filter used in ``data_prep.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C

RESOLVED = {"Fully Paid", "Charged Off", "Default"}


def main(raw_path: str):
    df = pd.read_csv(raw_path, usecols=["id", "issue_d", "term", "loan_status"], low_memory=False)
    df = df[df["id"].notna()].copy()
    df = df[~df["loan_status"].astype(str).str.contains("Does not meet", na=False)].copy()
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%y", errors="coerce")
    df["term_months"] = df["term"].astype(str).str.extract(r"(\d+)").astype(float)
    df = df.dropna(subset=["issue_d", "term_months"])
    df["issue_year"] = df["issue_d"].dt.year
    df["resolved"] = df["loan_status"].isin(RESOLVED)
    df["bad"] = df["loan_status"].isin({"Charged Off", "Default"})
    df["seasoned"] = (
        df["issue_d"] + pd.to_timedelta(df["term_months"] * 30.44, unit="D")
        <= pd.Timestamp(C.SNAPSHOT_DATE)
    )

    g = (
        df.groupby(["issue_year", "term_months"], observed=True)
        .agg(issued=("id", "size"), resolved=("resolved", "sum"), seasoned=("seasoned", "sum"),
             bad_resolved=("bad", "sum"))
        .reset_index()
    )
    g["resolution_rate"] = g["resolved"] / g["issued"]
    g["seasoned_rate"] = g["seasoned"] / g["issued"]
    g["default_rate_resolved"] = g["bad_resolved"] / g["resolved"]
    g["term"] = g["term_months"].astype(int).astype(str) + "m"
    g.to_csv(C.TABLES / "data_censoring.csv", index=False)
    print(g.round(3).to_string(index=False))

    seasoned = df[df["seasoned"] & df["resolved"]]
    print(f"\nseasoned & resolved: {len(seasoned):,}  default rate: {seasoned['bad'].mean():.3%}")

    pivot = g.pivot(index="issue_year", columns="term", values="resolution_rate")
    ax = pivot.plot(kind="bar", figsize=(8.5, 4.4), color=["#2E86AB", "#D1495B"])
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set(title="Share of loans with a final outcome by vintage (snapshot Jan-2016)",
           xlabel="Issue year", ylabel="Resolved share")
    ax.legend(title="Term", frameon=False)
    ax.set_xticklabels([str(i) for i in pivot.index], rotation=0)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(C.FIGURES / "00_resolution_by_vintage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("figure -> 00_resolution_by_vintage.png")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else str(
        C.DATA_RAW / "loan_data_2007_2014" / "loan_data_2007_2014.csv"
    )
    main(path)

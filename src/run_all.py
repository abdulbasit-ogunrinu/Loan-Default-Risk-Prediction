"""Run the full Loan Default Risk Prediction pipeline in order."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
RAW = ROOT / "data" / "raw" / "loan_data_2007_2014" / "loan_data_2007_2014.csv"


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(SRC / script), *args]
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    if not RAW.exists():
        raise SystemExit(
            f"Raw dataset not found at {RAW}\n"
            "Download devanshi23/loan-data-2007-2014 from Kaggle and extract it there."
        )
    run("data_prep.py", str(RAW))
    run("censoring.py")
    run("eda.py")
    run("modeling.py")
    print("\nDone. See reports/report.md and reports/figures/.")


if __name__ == "__main__":
    main()

"""Monthly behavioural snapshots from UCI #350 (April–September 2005).

Month index follows the file: 1 = September, 6 = April. A snapshot at month k uses only months k and k+1;
its label is "two or more months late" in month k-1, and for the September snapshot (k=1) the file's
default flag for October.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/default of credit card clients.xls"
RAW_SHA = "30c6be3a"  # prefix of the SHA-256 recorded in credit-risk-validation/decisions.md
MONTHS = {5: "2005-05", 4: "2005-06", 3: "2005-07", 2: "2005-08", 1: "2005-09"}
NUMERIC = ["LIMIT_BAL", "BILL_0", "BILL_1", "PAYAMT_0", "UTIL_0", "PAYR_0"]
ORDERED = ["STATUS_0", "STATUS_1"]
NOMINAL = ["EDUCATION"]
FEATURES = [*NUMERIC, *ORDERED, *NOMINAL]


def load(path=RAW):
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest().startswith(RAW_SHA), "not the UCI #350 file"
    df = pd.read_excel(path, header=1, engine="calamine")
    df = df.rename(columns={"PAY_0": "PAY_1", "default payment next month": "default"})
    assert df.shape == (30000, 25) and df["ID"].is_unique
    split = pd.read_csv(ROOT / "data/splits.csv").set_index("ID")["split"]
    df["split"] = df["ID"].map(split)
    test_ids = ",".join(map(str, sorted(df.loc[df["split"] == "test", "ID"])))
    assert hashlib.sha256(test_ids.encode()).hexdigest() == (ROOT / "data/test_ids.sha256").read_text().strip()
    return df


def snapshot(df, k):
    s = pd.DataFrame({"ID": df["ID"], "split": df["split"], "LIMIT_BAL": df["LIMIT_BAL"], "EDUCATION": df["EDUCATION"],
                      "STATUS_0": df[f"PAY_{k}"], "STATUS_1": df[f"PAY_{k + 1}"],
                      "BILL_0": df[f"BILL_AMT{k}"], "BILL_1": df[f"BILL_AMT{k + 1}"], "PAYAMT_0": df[f"PAY_AMT{k}"]})
    s["UTIL_0"] = s["BILL_0"] / s["LIMIT_BAL"]
    s["PAYR_0"] = np.where(s["BILL_1"] > 0, s["PAYAMT_0"] / s["BILL_1"].clip(lower=1), np.nan)
    s["y"] = (df["default"] if k == 1 else (df[f"PAY_{k - 1}"] >= 2)).astype(int)
    s["month"] = MONTHS[k]
    return s


def snapshots(df):
    return {MONTHS[k]: snapshot(df, k) for k in sorted(MONTHS, reverse=True)}

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

ALERT, ACTION = 0.10, 0.25  # PSI levels, frozen 2026-12-24 (industry rule of thumb)


def gini(y, p):
    return float(2 * roc_auc_score(y, p) - 1)


def ks(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def hosmer_lemeshow(y, p, g=10):
    """df = groups: PDs judged on rows they were not fitted on (credit-risk-validation decisions.md)."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["g"] = pd.qcut(d["p"].rank(method="first"), g, labels=False)
    t = d.groupby("g").agg(n=("y", "size"), o=("y", "sum"), e=("p", "sum"))
    chi = (((t["o"] - t["e"]) ** 2) / (t["e"] * (1 - t["e"] / t["n"]))).sum()
    return float(chi), float(stats.chi2.sf(chi, g))


def psi(expected, actual, bins=10):
    """Population stability index on quantile bins of `expected`."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def csi(expected_labels, actual_labels):
    """PSI over the scorecard's own bins (categorical labels)."""
    cats = sorted(set(expected_labels) | set(actual_labels), key=str)
    e = pd.Series(expected_labels).value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-6)
    a = pd.Series(actual_labels).value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-6)
    return float(np.sum((a - e) * np.log(a / e)))


def level(x):
    return "action" if x >= ACTION else "alert" if x >= ALERT else "ok"

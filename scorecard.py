"""WoE scorecard, adapted from SETOsfk/credit-risk-validation (model.py) so that the feature lists are arguments.

Monotone WoE binning, IV and correlation screening, logistic regression with positive WoE coefficients only.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

MIN_BIN, MIN_CAT, MIN_IV, MAX_CORR = 0.05, 0.02, 0.02, 0.7
PDO, BASE_SCORE, BASE_ODDS = 20, 600, 50


def _rates(codes, y):
    g = pd.DataFrame({"b": codes, "y": np.asarray(y)}).groupby("b", sort=True)["y"]
    return g.size(), g.mean()


def bin_numeric(x, y, n_start=20):
    s, ys = x.dropna(), y[x.notna()]
    direction = np.sign(stats.spearmanr(s, ys).statistic) or 1.0
    cuts = [-np.inf, *np.unique(np.quantile(s, np.linspace(0, 1, n_start + 1))[1:-1]), np.inf]
    while len(cuts) > 2:
        size, rate = _rates(pd.cut(s, cuts, labels=False), ys)
        if len(size) < len(cuts) - 1:
            empty = sorted(set(range(len(cuts) - 1)) - set(size.index))[0]
            cuts.pop(empty + 1 if empty + 1 < len(cuts) - 1 else empty)
            continue
        r, n = rate.to_numpy(), size.to_numpy()
        bad_steps = np.where(np.diff(r) * direction <= 0)[0]
        small = np.where(n < MIN_BIN * len(y))[0]
        if len(bad_steps):
            i = bad_steps[np.argmin(np.abs(np.diff(r))[bad_steps])]
        elif len(small):
            j = small[np.argmin(n[small])]
            i = 0 if j == 0 else j - 1 if j == len(r) - 1 or abs(r[j] - r[j - 1]) <= abs(r[j + 1] - r[j]) else j
        else:
            break
        cuts.pop(i + 1)
    return {"kind": "numeric", "cuts": cuts}


def bin_categorical(x, y, ordered):
    groups = [[v] for v in sorted(x.unique())]
    while len(groups) > 1:
        size, rate = _rates(x.map({v: k for k, g in enumerate(groups) for v in g}), y)
        n, r = size.to_numpy(), rate.to_numpy()
        small = np.where(n < MIN_CAT * len(y))[0]
        if not len(small):
            break
        j = small[np.argmin(n[small])]
        cand = [k for k in (j - 1, j + 1) if 0 <= k < len(groups)] if ordered else [k for k in range(len(groups)) if k != j]
        k = min(cand, key=lambda c: abs(r[c] - r[j]))
        groups[min(j, k)] = sorted(groups[j] + groups[k])
        del groups[max(j, k)]
    return {"kind": "categorical", "groups": groups}


def bin_names(spec):
    if spec["kind"] == "categorical":
        return ["/".join(map(str, g)) for g in spec["groups"]] + ["unseen"]
    c = spec["cuts"]
    if len(c) == 2:
        return ["all", "missing"]
    f = lambda v: f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"
    return [f"≤{f(c[1])}"] + [f"{f(a)} – {f(b)}" for a, b in zip(c[1:-2], c[2:-1])] + [f">{f(c[-2])}", "missing"]


def labels(spec, x):
    names = bin_names(spec)
    if spec["kind"] == "numeric":
        return pd.cut(x, spec["cuts"], labels=names[:-1]).astype(object).where(x.notna(), "missing")
    return x.map({v: name for g, name in zip(spec["groups"], names) for v in g}).fillna("unseen")


def woe_table(lab, y, order):
    t = pd.DataFrame({"bin": lab, "y": np.asarray(y)}).groupby("bin")["y"].agg(n="size", bad="sum")
    t = t.reindex([b for b in order if b in t.index])
    t["good"] = t["n"] - t["bad"]
    B, G = t["bad"].sum(), t["good"].sum()
    t["bad_rate"] = t["bad"] / t["n"]
    t["woe"] = np.log(((t["bad"] + 0.5) / B) / ((t["good"] + 0.5) / G))
    t["iv"] = (t["bad"] / B - t["good"] / G) * t["woe"]
    return t


def woe(specs, df, features):
    return pd.DataFrame({f: labels(specs[f], df[f]).map(specs[f]["table"]["woe"]).fillna(0.0).astype(float)
                         for f in features}, index=df.index)


def fit(df, y, numeric, ordered, nominal=()):
    """Returns a plain dict (picklable); `y` is a 0/1 array aligned with df."""
    y = pd.Series(np.asarray(y), index=df.index)
    specs = {}
    for f in [*numeric, *ordered, *nominal]:
        spec = bin_numeric(df[f], y) if f in numeric else bin_categorical(df[f], y, ordered=f in ordered)
        spec["table"] = woe_table(labels(spec, df[f]), y, bin_names(spec))
        specs[f] = spec
    iv = pd.Series({f: specs[f]["table"]["iv"].sum() for f in specs}).sort_values(ascending=False)
    dropped = {f: f"IV {iv[f]:.3f} < {MIN_IV}" for f in iv.index if iv[f] < MIN_IV}
    keep = [f for f in iv.index if f not in dropped]
    W = woe(specs, df, keep)
    corr, chosen = W.corr(), []
    for f in keep:
        clash = [g for g in chosen if abs(corr.loc[f, g]) > MAX_CORR]
        if clash:
            dropped[f] = f"WoE correlation {corr.loc[f, clash[0]]:.2f} with {clash[0]}"
        else:
            chosen.append(f)
    while True:
        lr = LogisticRegression(C=1e6, max_iter=5000).fit(W[chosen], y)
        coef = pd.Series(lr.coef_[0], index=chosen)
        if (coef > 0).all():
            break
        dropped[coef.idxmin()] = f"coefficient {coef.min():.3f} has the wrong sign"
        chosen.remove(coef.idxmin())
    return {"specs": {f: specs[f] for f in chosen}, "iv": iv.round(4).to_dict(), "features": chosen,
            "intercept": float(lr.intercept_[0]), "coef": coef.to_dict(), "dropped": dropped}


def predict(sc, df):
    """(score points, PD) for each row."""
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    W = woe(sc["specs"], df, sc["features"])
    logit = sc["intercept"] + W.to_numpy() @ np.array([sc["coef"][f] for f in sc["features"]])
    return offset - factor * logit, 1 / (1 + np.exp(-logit))


def fit_bands(p, y):
    """Master scale: the WoE binning applied to the PD itself (monotone, each band >= 5% of rows); band PD = observed rate."""
    cuts = bin_numeric(pd.Series(p), pd.Series(np.asarray(y)))["cuts"]
    rates = pd.Series(np.asarray(y)).groupby(pd.cut(p, cuts, labels=False)).mean()
    return {"cuts": [float(c) for c in cuts], "pd": [float(rates[i]) for i in range(len(cuts) - 1)]}


def banded(bands, p):
    idx = pd.cut(p, bands["cuts"], labels=False)
    return np.asarray(bands["pd"])[np.asarray(idx, dtype=int)]


def to_json(sc):
    """Plain JSON for the service: bins, WoE per bin, coefficients, master scale. Infinite cut points become null."""
    def spec(f):
        sp = sc["specs"][f]
        out = {"kind": sp["kind"], "woe": {str(k): float(v) for k, v in sp["table"]["woe"].items()}}
        if sp["kind"] == "numeric":
            out["cuts"] = [None if not np.isfinite(c) else float(c) for c in sp["cuts"]]
        else:
            out["groups"] = [[int(v) for v in g] for g in sp["groups"]]
        return out
    nul = lambda c: None if not np.isfinite(c) else float(c)
    return {"features": sc["features"], "intercept": sc["intercept"], "coef": {f: float(v) for f, v in sc["coef"].items()},
            "specs": {f: spec(f) for f in sc["features"]},
            "bands": {"cuts": [nul(c) for c in sc["bands"]["cuts"]], "pd": sc["bands"]["pd"]}}


def from_json(js):
    """Inverse of to_json, in the shape predict() expects."""
    inf = lambda c, i, n: (-np.inf if i == 0 else np.inf) if c is None else c
    specs = {}
    for f, sp in js["specs"].items():
        s = {"kind": sp["kind"], "table": {"woe": sp["woe"]}}
        if sp["kind"] == "numeric":
            s["cuts"] = [inf(c, i, len(sp["cuts"])) for i, c in enumerate(sp["cuts"])]
        else:
            s["groups"] = sp["groups"]
        specs[f] = s
    cuts = js["bands"]["cuts"]
    return {"features": js["features"], "intercept": js["intercept"], "coef": js["coef"], "specs": specs,
            "bands": {"cuts": [inf(c, i, len(cuts)) for i, c in enumerate(cuts)], "pd": js["bands"]["pd"]}}

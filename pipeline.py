"""Monthly train → gate → score → monitor loop over five real months, tracked in MLflow.

Usage: python pipeline.py            (writes results.json, model/champion.json, model/model_card.json)
"""
import hashlib
import json
import pickle  # MLflow artefact only; the service reads model/champion.json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

import data
import gate
import scorecard as scm
from metrics import ACTION, ALERT, csi, gini, hosmer_lemeshow, ks, level, psi

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "credit-scorecard"
SEED = 2026


class Scorecard(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.sc = pickle.loads(Path(context.artifacts["scorecard"]).read_bytes())

    def predict(self, context, model_input, params=None):
        return pd.Series(scm.predict(self.sc, model_input)[1], index=model_input.index)


def evaluate(sc, d):
    """Gini/KS on the raw PD; calibration on the master-scale PD that the service returns (PLAN.md gate rule)."""
    _, p = scm.predict(sc, d)
    pb = scm.banded(sc["bands"], p)
    return {"n": int(len(d)), "gini": gini(d["y"], p), "ks": ks(d["y"], p), "hl_p": hosmer_lemeshow(d["y"], pb)[1],
            "hl_p_raw": hosmer_lemeshow(d["y"], p)[1], "observed_rate": float(d["y"].mean()), "mean_pd": float(pb.mean())}


def train(snap, month, client):
    dev = snap[snap["split"] == "dev"]
    sc = scm.fit(dev, dev["y"], data.NUMERIC, data.ORDERED, data.NOMINAL)
    sc["trained_on"] = month
    sc["train_scores"], p_dev = scm.predict(sc, dev)
    sc["bands"] = scm.fit_bands(p_dev, dev["y"])
    with mlflow.start_run(run_name=f"train-{month}") as run:
        val = evaluate(sc, snap[snap["split"] == "validation"])
        mlflow.log_params({"month": month, "n_dev": len(dev), "features": ",".join(sc["features"])})
        mlflow.log_metrics({f"val_{k}": v for k, v in val.items() if k != "n"})
        path = ROOT / "mlruns_tmp_scorecard.pkl"
        path.write_bytes(pickle.dumps(sc))
        info = mlflow.pyfunc.log_model(name="model", python_model=Scorecard(), artifacts={"scorecard": str(path)},
                                       code_paths=["scorecard.py"], registered_model_name=MODEL_NAME)
        path.unlink()
        sc["version"] = int(info.registered_model_version)
        sc["run_id"] = run.info.run_id
    return sc


def monitor(champion, snap):
    """No labels needed: score and feature drift of this month's test clients against the champion's training month."""
    test = snap[snap["split"] == "test"]
    scores = scm.predict(champion, test)[0]
    dev_month = champion["dev_frame"]
    out = {"psi_score": psi(champion["train_scores"], scores),
           "csi": {f: csi(scm.labels(champion["specs"][f], dev_month[f]), scm.labels(champion["specs"][f], test[f]))
                   for f in champion["features"]}}
    # Added 2026-12-24 after the first run: the September coding change was invisible in the model's own bins
    # (code 1 shares a bin with code 0), so categorical inputs are also compared on their raw codes.
    out["raw_code_psi"] = {f: csi(dev_month[f], test[f]) for f in (*data.ORDERED, *data.NOMINAL)}
    out["level_bins_only"] = level(max(out["psi_score"], *out["csi"].values()))
    out["level"] = level(max(out["psi_score"], *out["csi"].values(), *out["raw_code_psi"].values()))
    return out


def simulate_alarms(sc, snap, n_draw=1000):
    """Labelled simulation: how often PSI fires with no drift, and with a share of low-limit clients mixed in."""
    rng = np.random.default_rng(SEED)
    pool = snap[snap["split"] != "dev"]
    low = pool[pool["LIMIT_BAL"] <= 50000]
    s_pool, s_low = scm.predict(sc, pool)[0], scm.predict(sc, low)[0]
    n = int((snap["split"] == "test").sum())
    res = {}
    for share in (0.0, 0.1, 0.2, 0.3, 0.5):
        k = int(round(share * n))
        vals = np.array([psi(sc["train_scores"], np.concatenate([rng.choice(s_pool, n - k), rng.choice(s_low, k)]))
                         for _ in range(n_draw)])
        res[f"{share:.1f}"] = {"median_psi": float(np.median(vals)), "alert_rate": float((vals >= ALERT).mean()),
                               "action_rate": float((vals >= ACTION).mean())}
    res["low_limit_share_in_pool"] = float(len(low) / len(pool))
    return res


def main():
    df = data.load()
    snaps = data.snapshots(df)
    months = list(snaps)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("monthly-scorecard")
    client = MlflowClient()

    models = {}
    for m in months[:-1]:
        models[m] = train(snaps[m], m, client)
        models[m]["dev_frame"] = snaps[m][snaps[m]["split"] == "dev"]

    first = months[0]
    champion = models[first]
    client.set_registered_model_alias(MODEL_NAME, "champion", champion["version"])
    log, policies = [], {"frozen": [], "always_retrain": [], "gated": []}
    for i, m in enumerate(months[1:], start=1):
        snap, prev = snaps[m], months[i - 1]
        test = snap[snap["split"] == "test"]
        drift = monitor(champion, snap)
        perf = {"frozen": evaluate(models[first], test), "always_retrain": evaluate(models[prev], test),
                "gated": evaluate(champion, test)}
        for k, v in perf.items():
            policies[k].append({"month": m, **v})
        entry = {"month": m, "champion_trained_on": champion["trained_on"], "champion_version": champion["version"],
                 "drift": drift, "performance": perf}
        with mlflow.start_run(run_name=f"monitor-{m}"):
            mlflow.log_params({"month": m, "champion_version": champion["version"]})
            mlflow.log_metrics({"psi_score": drift["psi_score"], "test_gini": perf["gated"]["gini"],
                                "observed_rate": perf["gated"]["observed_rate"], "mean_pd": perf["gated"]["mean_pd"],
                                **{f"csi_{f}": v for f, v in drift["csi"].items()},
                                **{f"raw_psi_{f}": v for f, v in drift["raw_code_psi"].items()}})
        if m in models:  # labels for month m have arrived: retrain and gate
            val = snap[snap["split"] == "validation"]
            ch, chal = evaluate(champion, val), evaluate(models[m], val)
            promote, reason = gate.decide(ch, chal)
            entry["gate"] = {"challenger_trained_on": m, "champion": ch, "challenger": chal, "promote": promote,
                             "reason": reason}
            if promote:
                champion = models[m]
                client.set_registered_model_alias(MODEL_NAME, "champion", champion["version"])
        log.append(entry)

    sim = simulate_alarms(models[first], snaps[first])
    card = {"name": MODEL_NAME, "version": champion["version"], "trained_on": champion["trained_on"],
            "run_id": champion["run_id"], "features": champion["features"], "coef": champion["coef"],
            "intercept": champion["intercept"], "label": "2+ months late next month",
            "data_sha256_prefix": data.RAW_SHA, "gate": gate.__doc__.strip().splitlines()[0]}
    (ROOT / "model").mkdir(exist_ok=True)
    (ROOT / "model/champion.json").write_text(json.dumps(scm.to_json(champion), indent=1))
    (ROOT / "model/model_card.json").write_text(json.dumps(card, indent=1))
    res = {"months": months, "label_rate": {m: float(s["y"].mean()) for m, s in snaps.items()},
           "status1_count": {m: int((s["STATUS_0"] == 1).sum()) for m, s in snaps.items()},
           "log": log, "policies": policies, "alarm_simulation": sim, "final_champion": card,
           "trained": {m: {"version": s["version"], "features": s["features"], "dropped": s["dropped"]} for m, s in models.items()}}
    (ROOT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    r = main()
    for e in r["log"]:
        g = e.get("gate", {})
        print(e["month"], "champ", e["champion_trained_on"], "psi %.3f" % e["drift"]["psi_score"], e["drift"]["level"],
              {k: round(v["gini"], 3) for k, v in e["performance"].items()},
              "obs %.3f pd %.3f" % (e["performance"]["gated"]["observed_rate"], e["performance"]["gated"]["mean_pd"]),
              "gate:", g.get("promote"), g.get("reason"))
    print(json.dumps(r["alarm_simulation"], indent=1))

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import gate
import scorecard as scm
from metrics import csi, hosmer_lemeshow, psi

ROOT = Path(__file__).resolve().parent


def test_gate_rules():
    ok = {"gini": 0.70, "hl_p": 0.30}
    assert gate.decide(ok, {"gini": 0.71, "hl_p": 0.30})[0]
    assert not gate.decide(ok, {"gini": 0.71, "hl_p": 0.01})[0]           # challenger miscalibrated
    assert not gate.decide(ok, {"gini": 0.68, "hl_p": 0.90})[0]           # loses more than 0.01 Gini
    assert gate.decide({"gini": 0.70, "hl_p": 0.01}, {"gini": 0.695, "hl_p": 0.5})[0]  # fixes calibration
    assert not gate.decide(ok, {"gini": 0.70, "hl_p": 0.50})[0]           # no improvement


def test_psi_zero_on_same_sample_and_large_on_shift():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-9
    assert psi(x, x + 1) > 0.25


def test_csi_flags_new_code():
    assert csi([0] * 90 + [1] * 10, [0] * 90 + [1] * 10) < 1e-9
    assert csi([0] * 100, [0] * 80 + [1] * 20) > 0.25


def test_hosmer_lemeshow_size():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.6, 3000)
    rejections = np.mean([hosmer_lemeshow(rng.binomial(1, p), p)[1] < 0.05 for _ in range(200)])
    assert rejections < 0.10


def test_json_round_trip_and_monotone_bands():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"x": rng.normal(size=4000), "c": rng.integers(0, 3, 4000)})
    y = rng.binomial(1, 1 / (1 + np.exp(-(df["x"] + 0.5 * df["c"] - 1.5))))
    sc = scm.fit(df, y, numeric=["x"], ordered=["c"])
    p = scm.predict(sc, df)[1]
    sc["bands"] = scm.fit_bands(p, y)
    back = scm.from_json(json.loads(json.dumps(scm.to_json(sc))))
    assert np.allclose(scm.predict(back, df)[1], p)
    assert np.all(np.diff(back["bands"]["pd"]) > 0)


@pytest.mark.skipif(not (ROOT / "model/champion.json").exists(), reason="run pipeline.py first")
def test_service():
    from app import app
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    base = {"LIMIT_BAL": 50000, "EDUCATION": 2, "STATUS_1": 0, "BILL_0": 40000, "BILL_1": 38000, "PAYAMT_0": 1500}
    r = c.post("/score", json={"clients": [{**base, "STATUS_0": -1}, {**base, "STATUS_0": 3}]}).json()
    good, late = r["results"]
    assert late["pd"] > good["pd"] and late["score"] < good["score"]
    assert c.post("/score", json={"clients": [{**base, "STATUS_0": 12}]}).status_code == 422
    assert c.post("/score", json={"clients": []}).status_code == 422

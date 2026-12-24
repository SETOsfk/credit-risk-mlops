"""Scoring service: POST /score, GET /health, GET /model. Reads model/champion.json and model/model_card.json."""
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

import scorecard as scm

ROOT = Path(__file__).resolve().parent
MODEL = scm.from_json(json.loads((ROOT / "model/champion.json").read_text()))
CARD = json.loads((ROOT / "model/model_card.json").read_text())
KNOWN = {f: {v for g in s["groups"] for v in g} for f, s in MODEL["specs"].items() if s["kind"] == "categorical"}
Status = Field(ge=-2, le=9, description="Repayment status: -2 no use, -1 paid in full, 0 revolving, 1-9 months late")


class Client(BaseModel):
    LIMIT_BAL: float = Field(gt=0, description="Credit limit (NT$)")
    EDUCATION: int = Field(ge=0, le=6)
    STATUS_0: int = Status
    STATUS_1: int = Status
    BILL_0: float = Field(description="This month's bill (NT$); negative means a credit balance")
    BILL_1: float = Field(description="Last month's bill (NT$)")
    PAYAMT_0: float = Field(ge=0, description="Payment made this month (NT$)")


class Scored(BaseModel):
    score: float
    pd: float
    band: int
    warnings: list[str]


class Request(BaseModel):
    clients: list[Client] = Field(min_length=1, max_length=5000)


class Response(BaseModel):
    model_version: int
    results: list[Scored]


app = FastAPI(title="Credit scorecard service", version=str(CARD["version"]))


@app.get("/health")
def health() -> dict[str, Literal["ok"]]:
    return {"status": "ok"}


@app.get("/model")
def model() -> dict:
    return CARD


@app.post("/score")
def score(req: Request) -> Response:
    df = pd.DataFrame([c.model_dump() for c in req.clients])
    df["UTIL_0"] = df["BILL_0"] / df["LIMIT_BAL"]
    df["PAYR_0"] = np.where(df["BILL_1"] > 0, df["PAYAMT_0"] / df["BILL_1"].clip(lower=1), np.nan)
    pts, p = scm.predict(MODEL, df)
    band = pd.cut(p, MODEL["bands"]["cuts"], labels=False).astype(int)
    results = []
    for i, row in df.iterrows():
        warn = [f"{f}={row[f]} was not seen in training; scored as average risk" for f, vals in KNOWN.items() if row[f] not in vals]
        results.append(Scored(score=round(float(pts[i]), 1), pd=MODEL["bands"]["pd"][band[i]], band=int(band[i]), warnings=warn))
    return Response(model_version=CARD["version"], results=results)

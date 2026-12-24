# Credit risk model in production — plan (2026-12-24)

## Question

The P1 project (`SETOsfk/credit-risk-validation`) built and validated a credit-risk scorecard once, on a frozen test set. A bank runs such a model every month. Can the model be served, monitored and retrained by a pipeline, and does the monitoring catch the changes that matter without raising false alarms?

## Why this project (market check)

- `17_ik_gozunden.md` §3, 15 ads read in detail (2026-11-30): production / MLOps (Docker, MLflow, Airflow, API) asked in 4 — Aksigorta, ICterra (Docker + API + AWS/Azure), Boyner ("from PoC to production").
- Banking/finance/insurance is the largest sector in the sample (27.8% of 126 ads); model risk and validation roles repeat (Akbank ×2).
- Already shown: Docker and CI (P3). Not yet shown: experiment tracking and a model registry, scheduled scoring and retraining, drift monitoring over time, a live API on a cloud host.

## Data

UCI #350 *Default of Credit Card Clients* (Yeh 2009, CC BY 4.0), the same file and the same frozen 60/20/20 split as P1 (`test_ids.sha256` is checked).

The file holds six months of repayment status, bills and payments per client (April–September 2005). That allows a real out-of-time sequence: **monthly behavioural snapshots**. For month *m* (May … September) a client's features come only from months ≤ *m*; the label is "30+ days late in month *m*+1" (repayment status ≥ 1), and for September it is the file's own default flag for October. Train on one month, score the next: drift in the monitoring is then real, not injected.

Known issue to watch: repayment-status code 1 appears 3,688 times in September but at most 28 times in April–August (P1 `decisions.md`), so the months were not coded the same way. A drift monitor should flag it; the plan records how the pipeline handles it rather than hiding it.

## Pipeline

| Step | What | Tool |
|---|---|---|
| Train | Scorecard (P1 code, WoE + logistic) and monotone LightGBM per monthly snapshot | scikit-learn, LightGBM |
| Track | Every run logs parameters, metrics (Gini, KS, Brier, HL p, PSI), artefacts and data hash | MLflow (local file store, committed summaries) |
| Registry | One registered model; alias `champion`; a challenger is promoted only through a written gate | MLflow Model Registry |
| Gate | Challenger replaces champion only if Gini on the next month is not lower by more than its bootstrap noise, HL p ≥ 0.05 after the band map, and no monotonicity rule is broken | `gate.py`, unit-tested |
| Score | Monthly batch scoring job | GitHub Actions `schedule` + `workflow_dispatch` |
| Monitor | Score PSI, feature CSI, predicted vs observed default rate when labels arrive, alert levels 0.10 / 0.25 | `monitor.py` |
| Serve | `/score` (one or many clients, validated input), `/health`, `/model` (version, training data hash, metrics) | FastAPI + pydantic, Docker |
| Deploy | Free cloud host from the GitHub repo | Render or Hugging Face Spaces (needs Sertan's account) |

## Measurements

1. **Out-of-time performance:** Gini and calibration for each month scored by the model trained on the month before, vs a model frozen at the first month. Does retraining pay?
2. **Monitoring on real months:** which months the PSI/CSI alarms fire on, and whether they fire before performance drops.
3. **Alarm calibration (simulation, labelled as such):** false-alarm rate of PSI 0.10 / 0.25 on 1,000 random draws from one month (no drift), and detection rate on draws shifted towards the low-limit segment by fixed amounts.
4. **Gate:** how many promotions the gate allows over the months and what a no-gate policy would have done.
5. **Service:** p50 / p95 latency for one client and for 1,000 clients, measured locally and on the host; cold start on the free tier.

Frozen before running: alert thresholds, gate rules, month order. Any later change is written in `decisions.md` with its reason.

## Deliverables

English README (results first, negative results under their own heading) · `BILMEN_GEREKENLER` · portfolio page with an interactive monitoring dashboard · live API link · two LinkedIn posts · CV line only after measurement.

## What this will not claim

No real bank data and no real deployment inside a bank. The monthly snapshots come from one 2005 cohort; the label for May–August is next-month delinquency, not default. Free-tier latency is not production latency.

## Feasibility check (2026-12-24)

Share of clients 30+ days late (status ≥ 1) by month: Apr 10.3%, May 9.9%, Jun 11.7%, Jul 14.0%, Aug 14.8%, Sep 22.7%. Code 1 counts: 0, 0, 2, 4, 28, 3,688. The September jump comes almost entirely from code 1 (status ≥ 2 stays at 10.4%), so the label definition for the snapshots must be fixed before training (≥ 1 vs ≥ 2) and the September coding change is a real drift event for the monitor.

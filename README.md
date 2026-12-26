# Credit risk model in production: monthly scoring, monitoring and a retraining gate

The [credit-risk-validation](https://github.com/SETOsfk/credit-risk-validation) project built and validated a scorecard once. This project runs a scorecard the way a bank does: every month it scores new data, checks for drift, retrains, and lets a new model in only through a written gate. Every run is tracked in MLflow, the champion is served by a FastAPI service in Docker, and GitHub Actions tests, builds and re-runs the whole loop.

**Live API:** https://credit-risk-mlops-52y5.onrender.com/docs (Render free tier: it sleeps when idle, so the first call can take about 50 seconds).

The data have six real months (UCI *Default of Credit Card Clients*, Taiwan, April–September 2005, 30,000 clients), so the drift here is observed, not injected.

## Results (test clients, 6,000 per month, frozen split from the validation project)

| Scored month | Frozen May model | Retrain every month | Gated champion | Default/late rate | Monitor (as frozen) | Monitor + raw codes |
|---|---|---|---|---|---|---|
| June | 0.722 | 0.722 | 0.722 | 13.9% | ok | ok |
| July | 0.733 | 0.739 | 0.739 | 15.4% | ok | ok |
| August | 0.728 | 0.729 | 0.725 | 11.1% | ok | ok |
| **September** | **0.462** | **0.405** | **0.405** | 22.1% | **ok** | **action (PSI 0.645)** |

Gini on the raw PD. Label: two or more months late in the next month (June–August); the file's default flag for October (September).

**What September shows.** Repayment-status code 1 ("one month late") appears 28 times in August and 3,688 times in September: the month was coded differently. The August model had put code 1 in the same bin as code 0, its lowest-risk group, so in September 762 test clients with code 1 (35.4% of whom defaulted) got a mean PD of 5.9%. The frozen May model had never seen code 1 and scored it as average risk, which is why it beat the retrained models by 0.057 Gini (95% bootstrap interval 0.044–0.069). The monitor as designed compared inputs in the model's own bins and said "ok"; a raw-code check, added after the miss, flags it at PSI 0.645.

Part of the September fall is the label, not drift: the default flag is a different target from "two months late". Without the code-1 clients, September Gini is still only 0.43 (August model) and 0.45 (May model).

**Retraining paid almost nothing in June–August.** The three policies differ by at most 0.006 Gini. Calibration moved with the monthly late rate (11.1%–15.4%): the master-scale PDs passed Hosmer–Lemeshow (p ≥ 0.05) on test clients only in July.

**Alarm calibration (simulation, labelled as such).** 1,000 draws of 6,000 clients from the May hold-out: PSI never reached 0.10 with no drift. Mixing in low-limit clients (≤ 50,000 NT$; 25.7% of the pool) at 30% raised it above 0.10 in 0.5% of draws; at 50%, in every draw. PSI on the score is a blunt detector of a segment shift.

## Gate

A challenger trained on the newest month replaces the champion only if, on that month's validation clients, its Gini is at most 0.01 below the champion's, its master-scale PDs pass Hosmer–Lemeshow (p ≥ 0.05), and it improves something (higher Gini, or the champion fails calibration). Decisions: June model promoted (Gini 0.692 vs 0.690), July model refused (no improvement), August model promoted (0.734 vs 0.720). Every decision is an MLflow run; the champion is the registry alias `champion`.

## Service

`POST /score` takes up to 5,000 clients and returns score points, the master-scale PD, its band and a warning for any category code the model never saw. `GET /model` returns the model card (version, training month, coefficients, data hash). `GET /health`.

Measured locally (uvicorn, one process): p50 6.3 ms / p95 6.9 ms for one client, p50 24.7 ms / p95 26.0 ms for 1,000 clients (`latency.py`).

## What did not work (negative results)

- The frozen monitor missed the biggest event in the data. Binned inputs hide a code that moves into an existing bin.
- The gate's "any Gini gain" rule promoted the June model on a 0.002 difference: noise. A minimum gain or a paired bootstrap would be stricter; the rule was kept as frozen.
- Retraining every month never beat the frozen model by more than 0.006 Gini, and in September it was clearly worse.
- First run judged calibration on raw PDs instead of the band map the plan specified; fixed and rerun (`decisions.md`).

## Run it

```bash
pip install -r requirements.txt
# put "default of credit card clients.xls" from https://archive.ics.uci.edu/dataset/350 into data/raw/
python pipeline.py           # 5 months: train, gate, score, monitor; MLflow in mlflow.db; writes results.json and model/
python -m pytest -q
uvicorn app:app              # or: docker build -t credit-scorecard . && docker run -p 8000:8000 credit-scorecard
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`ci.yml` runs the tests, builds the image and smoke-tests `/health`, `/model` and `/score`. `monthly.yml` re-runs the loop from the UCI file on the 1st of each month and fails if `results.json` is not reproduced.

## Limits

One 2005 cohort from Taiwan, not a bank's portfolio. The May–August label is next-month delinquency, not default. Free-tier hosting latency is not production latency. Data: Yeh, I.-C. (2009), UCI Machine Learning Repository, doi:10.24432/C55S3H, CC BY 4.0.

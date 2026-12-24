"""p50/p95 latency of /score for 1 and 1,000 clients. Usage: python latency.py http://127.0.0.1:8000 [n_requests]"""
import json
import statistics
import sys
import time

import httpx

import data

url, n = sys.argv[1].rstrip("/"), int(sys.argv[2]) if len(sys.argv) > 2 else 200
snap = data.snapshot(data.load(), 1)
test = snap[snap["split"] == "test"]
cols = ["LIMIT_BAL", "EDUCATION", "STATUS_0", "STATUS_1", "BILL_0", "BILL_1", "PAYAMT_0"]
rows = json.loads(test[cols].to_json(orient="records"))
out = {}
with httpx.Client(timeout=120) as c:
    t0 = time.perf_counter(); c.get(url + "/health"); out["first_health_s"] = time.perf_counter() - t0
    for size, reps in ((1, n), (1000, max(n // 10, 5))):
        times = []
        for i in range(reps):
            body = {"clients": rows[(i * size) % 5000:(i * size) % 5000 + size]}
            t0 = time.perf_counter()
            r = c.post(url + "/score", json=body)
            times.append((time.perf_counter() - t0) * 1000)
            r.raise_for_status()
        q = statistics.quantiles(times, n=20)
        out[f"{size}_clients_ms"] = {"p50": statistics.median(times), "p95": q[18], "n": reps}
print(json.dumps(out, indent=1))

# Local Docker API Smoke Test & Latency Benchmark

Recorded: 2026-12-06 UTC
Service URL: `http://localhost:8101` (container port `8080`, non-root `appuser`, read-only `/app/artifacts:ro` mount)
Model Version: `0.1.0` (`logistic_regression`, `raw`, frozen threshold `0.466908`)

## 1. Environment & Serving Configuration

- **Host CPU / OS:** 2 vCPU, `Linux-6.18.65-x86_64-with-glibc2.39`
- **Python:** `3.12.16` (locked Poetry `2.5.1` runtime deps)
- **Worker Processes:** `1` (`uvicorn` single worker)
- **Batch Size:** `1` record per HTTP request
- **Image Build + First Start:** `104,188 ms` (includes initial Docker image build)
- **Container Cold-Start to Healthy (cached image, incl. 5s healthcheck `start_period`):** `11,790 ms`

## 2. Exact Commands Executed

```bash
docker compose config
docker compose up --build --wait
curl --fail-with-body http://localhost:8101/health
curl --fail-with-body -H "Content-Type: application/json" \
  --data-binary "@heart-disease-tabular/examples/predict.json" \
  http://localhost:8101/predict
curl -i -H "Content-Type: application/json" \
  --data-binary "@heart-disease-tabular/examples/predict_invalid.json" \
  http://localhost:8101/predict
docker compose down
```

## 3. Smoke Check Responses (Invented Payloads Only)

### `GET /health` → `200 OK`

```json
{
  "status": "ready",
  "model_version": "0.1.0",
  "research_demo": true
}
```

### `POST /predict` (valid `examples/predict.json`) → `200 OK`

```json
{
  "model_version": "0.1.0",
  "score": 0.778045,
  "decision": true,
  "threshold": 0.466908,
  "research_demo": true
}
```

### `POST /predict` (invalid `examples/predict_invalid.json`, `cp = 99`) → `422 Unprocessable Entity`

```json
{
  "error": "validation_error",
  "message": "Request payload failed schema validation.",
  "request_id": "1f93ed53-4892-4773-a8f2-5bcee4486e28",
  "fields": [
    "cp"
  ]
}
```

Notice the error response identifies only the failing field name (`cp`) and omits the raw input value (`99`).

## 4. Structured Stdout Log Sample

```json
{"request_id":"7cc9ceb7-c248-4de6-9c54-44ab245ef889","route":"/predict","method":"POST","status":200,"elapsed_ms":10.452,"model_version":"0.1.0","score_bucket":"medium"}
{"request_id":"feee5ccc-8517-4e45-91e8-9559d6c34092","route":"/predict","method":"POST","status":200,"elapsed_ms":10.437,"model_version":"0.1.0","score_bucket":"high"}
{"request_id":"56939700-e5e8-4cda-ba4f-bacef39371f3","route":"/health","method":"GET","status":200,"elapsed_ms":0.86,"model_version":"0.1.0"}
```

Raw request payloads, feature values, and full response bodies are never written to stdout logs.

## 5. Warmed HTTP Latency Benchmark (`n = 40` Invented Requests)

- **Warm-up Requests:** `5`
- **Measured Requests:** `40`
- **Warmed p50 Latency:** `13.68 ms`
- **Warmed p95 Latency:** `14.64 ms`
- **Max Latency:** `15.07 ms`
- **Validation Errors (valid batch):** `0`
- **Server Errors (5xx):** `0`
- **Simulated Invalid Fixture Check:** `1 / 1` rejected with `422 validation_error`

## 6. Model Optimization Trade-Off (Selected Logistic Regression vs Random Forest)

Measured offline on the same 40 fixed single-record invented inputs (5 warm-up + 40 timed `predict_proba` calls, single CPU process, `batch_size = 1`):

| Candidate | Train CV AP (mean ± SD) | Holdout AP | Offline p50 (ms) | Offline p95 (ms) | Serialized Artifact Size |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` (released) | `0.7824 ± 0.0880` | `0.8685` | `7.43 ms` | `8.59 ms` | `4,266 B` (~4.2 KB) |
| `random_forest` (`n_estimators=100, max_depth=3`) | `0.7661 ± 0.0930` | `0.8952` | `18.64 ms` | `20.59 ms` | `158,283 B` (~154.6 KB) |

**Trade-off summary:** Logistic Regression was selected pre-holdout on training CV AP (`0.7824` vs `0.7661`), is **2.4× faster at p95** (`8.59 ms` vs `20.59 ms`), and produces a **37× smaller artifact** (`4.2 KB` vs `154.6 KB`) with directly inspectable linear weights.

## 7. Failure & Rollback Verification

- Missing or SHA-256-tampered model bundles fail fast at FastAPI startup (`ModelLoadError` / `BundleVerificationError`, verified in `tests/test_predictor.py` and `tests/test_api.py`).
- An earlier tested rollback bundle (`artifacts/0.1.0-baseline`) is exported alongside `artifacts/0.1.0` so switching `MODEL_BUNDLE_DIR=/app/artifacts/0.1.0-baseline` restores a verified serving revision without rebuilding the container image.

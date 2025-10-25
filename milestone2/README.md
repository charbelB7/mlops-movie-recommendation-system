# Movie Recommendation Service

The movie recommendation service provides movie suggestions based on user preferences.

Uses **item-based collaborative filtering (IBCF)**.
`GET /recommend/<userid>` returns a single-line CSV of up to 20 movie IDs (best first).
`GET /health` returns service status.

The service by default runs on port 8080.

## Requirements

* Docker
* Python 3.13+. If you only use Docker, the runtime is already provided through `Dockerfile`.

## Run the Service

### Using Docker

#### Windows

```
cd milestone2\service
.\run.bat
```

To stop the service, use `.\stop.bat`.

#### Linux/Mac

```
cd milestone2/service
./run.sh
```

To stop the service, use `./stop.sh`.

### Without Docker

```
cd milestone2/service
pip install -r ../model/requirements.txt
python ../model/train_item_cf.py --out artifacts/artifacts.pkl.gz
pip install -r requirements.txt
python app.py
```

## Monitoring Dashboard

The service includes a Grafana dashboard for monitoring performance and metrics.

### Accessing Grafana Dashboard


1. After the service is started, access the Grafana dashboard at `http://localhost:3000`

2. Login credentials:
   - **Username:** `admin`
   - **Password:** `admin`

3. The dashboard provides real-time monitoring of:
   - Service health and performance metrics
   - Request rates and response times
   - Error rates and system status
   - Model performance indicators

## How it works
### Machine Learning Overview
- **Training:** Item-based Collaborative Filtering (IBCF) computed from the **final merged dataset** `clean_data.(parquet|csv)`.
  - Interaction score = explicit `rating` (1–5) when available, otherwise a pseudo-rating derived from `minutes_watched` (capped at 120 min and scaled to 1–5).
  - **Hybrid similarity** = 0.7 × collaborative cosine (user–item matrix) + 0.3 × content cosine (movie metadata from the merged dataset: genres, language, status, numeric features, etc.).
  - Keeps Top‑K neighbors per item (default K=100).
  - Popularity fallback ensures 20 results even for cold-start users.
- **Inference:** For a user, we score candidates by summing neighbor-similarity × user’s interaction score over the user’s seen items; exclude already watched items; pad with popularity.

### Important Files
- `milestone2/model` — code for training the recommendation model
  - `milestone2/model/requirements.txt` — Python dependencies
  - `milestone2/model/train_item_cf.py` — script to train the model and produce the artifacts
  - `milestone2/model/data/clean_data.*` — final merged dataset. Among other data files, this one should be used for training the production artifacts.
- `milestone2/service` — code for the recommendation service
  - `milestone2/service/app.py` — main Flask app with endpoint definitions
  - `milestone2/service/requirements.txt` — Python dependencies
  - `milestone2/service/artifacts/artifacts.pkl.gz` — model artifact. This file is automatically created by training, and is not meant to be manually edited.
- `milestone2/docker-compose.yml` — builds and runs the service.
  - `milestone2/Dockerfile` — Dockerfile for the service.

## Testing
You can find pytest-based unit tests for the service in `milestone2/tests/`. There are two types of tests:
- `unit`: unit tests (fast, isolated tests)
  - `tests/service`
- `integration`: integration tests (slower, tests actual service)
  - `tests/test_integration.py`

To execute test commands below, first `cd` to the `milestone2/` directory, then make sure to install dependencies:
```
pip install -r tests/requirements.txt
pip install -r service/requirements.txt
```

### Run Unit Tests
```
pytest -m unit
```

### Run Integration Tests
```
pytest -m integration
```

### Run with Coverage Report
```
pytest --cov=service -m unit
```
The tests achieve 100% coverage on the service code, except for `app.py`. The latter is covered through integration tests.


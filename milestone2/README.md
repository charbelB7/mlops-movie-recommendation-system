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
cd milestone2
.\run.bat
```

To stop the service, use `.\stop.bat`.

#### Linux/Mac

```
cd milestone2
chmod +x run.sh stop.sh
./run.sh
```

To stop the service, use `./stop.sh`.

### Without Docker

```
cd milestone2/service
pip install -r requirements.txt
ltt install torch
python app.py
```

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
  - `milestone2/model/train_item_cf.py` — script to train the collaborative filtering version of the model (AKA as Milestone 2 CF).
  - `milestone2/model/train_item_cf_ml.py` — script to train the ML version of the model (AKA as Milestone 2 ML).
  - `milestone2/model/data` — Merged dataset, both training and testing
- `milestone2/service` — code for the recommendation service
  - `milestone2/service/app.py` — main Flask app with endpoint definitions
  - `milestone2/service/artifacts` — model artifacts. These files are automatically created by training, and are not meant to be manually edited.
- `milestone2/tests` — data quality, unit and integration tests for the service
- `milestone2/evaluation` — offline training and comparison pipeline for Milestone 1/2 models. See the README in that directory for usage details.
- `milestone2/monitoring` — Kafka stream monitoring service. Is run alongside the recommendation service to collect and visualize metrics.
- `milestone2/grafana` — Grafana dashboard configuration for monitoring the service.
- `milestone2/prometheus` — Prometheus configuration for monitoring the service.
- `milestone2/docker-compose.yml` — builds and runs the service.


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
To run integration tests, ensure the following environment variable is set:
```
ARTIFACT_PATH=artifacts/milestone2_cf.pkl.gz
```

```
pytest -m integration
```

### Run with Coverage Report
```
pytest --cov=service -m unit
```
The tests achieve 100% coverage on the service code, except for `app.py`. The latter is covered through integration tests.

## Offline Evaluation

The evaluation suite trains and benchmarks the two recommenders we ship:

- **Milestone 1 CF** – legacy collaborative filtering baseline. (no longer deployed for milestone 2)
- **Milestone 2 CF** – hybrid collaborative filtering with demographic boosts.
- **Milestone 2 ML** – neural recommender that learns demographic weights.

Every run computes precision, recall, and NDCG at K ∈ {5, 10, 20} for the
overall test set as well as cold, warm, and mixed user cohorts. Results are
written to JSON so they can be reused in reports or plotted later.

### Quick Start

The comparison entrypoint lives in this directory. It will train models (unless
you tell it not to), evaluate them, and print a summary table.

#### Linux / macOS

```bash
cd team-7/milestone2/evaluation
./run_evaluation.sh
```

#### Windows (PowerShell)

```powershell
cd team-7/milestone2/evaluation
.\run_evaluation.bat
```

The first run can take several minutes because artifacts are built from scratch.
Subsequent runs reuse the artifacts in `milestone2/evaluation/results/` unless you pass
`--force-train`. By default, metrics are broken down by cold/warm/mixed user
cohorts; use `--no-segments` to evaluate all test users as a single group.

### Scripts

- `compare_models.py` – primary CLI for training (optional) and evaluation.
  Reports metrics for cold/warm/mixed users by default; use `--no-segments` to
  evaluate all test users as a single cohort. Use `--skip-train` when you only
  want to re-evaluate existing artifacts.
- `run_model_pipeline.py` – library entrypoint used by the CLI. Returns the
  metrics dictionary if you want to import the pipeline in notebooks.
- `train_models.py` – trains Milestone 1, Milestone 2 CF, and Milestone 2 ML
  models, storing results in `milestone2/evaluation/results/` by default. The helper scripts
  `train_models.sh` and `train_models.ps1` simply forward to this module.
- `run_evaluation.sh` / `run_evaluation.bat` – convenience wrappers that invoke
  `compare_models.py`. Set the `PYTHON` environment variable if you need a
  specific interpreter.

Artifacts and evaluation JSON files are stored in `milestone2/evaluation/results/` unless you
override `--output-dir`. The consolidated metrics snapshot is named
`comparison_segmented.json` and includes per-model and per-segment statistics
along with Milestone 2 ML deltas vs the hybrid CF model.

### Advanced Usage

Common flags for `compare_models.py`:

- `--force-train` – retrain models even if artifacts already exist.
- `--skip-train` – reuse existing artifacts and only run evaluation.
- `--ml-epochs`, `--ml-batch-size`, `--ml-lr` – override neural recommender
    hyperparameters when training the Milestone 2 ML model.
- `--ml-negatives` – control how many negative samples are generated per positive
    interaction when training the ML model.
- `--output-dir PATH` – store artifacts and metrics in a custom directory.
- `--quiet` – reduce logging from the training pipeline.

## Monitoring

### Grafana Dashboard

The service includes a Grafana dashboard for monitoring performance and metrics.

1. After the service is started, access the Grafana dashboard at `http://localhost:3000`

2. Login credentials:
   - **Username:** `admin`
   - **Password:** `admin`

3. The dashboard provides real-time monitoring of:
   - Service health and performance metrics
   - Request rates and response times
   - Error rates and system status
   - Model performance indicators
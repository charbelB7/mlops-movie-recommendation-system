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
.\run.bat
```

To stop the service, use `.\stop.bat`.

#### Linux/Mac

```
chmod +x run.sh stop.sh
./run.sh
```

To stop the service, use `./stop.sh`.

### Without Docker

```
cd service
pip install -r requirements.txt
ltt install torch
python app.py
```

## How it works

### Machine Learning Overview
- **Training:** Item-based Collaborative Filtering (IBCF) computed from the **final merged dataset** `clean_data.parquet`.
  - **Dynamic Data Pipeline:**
    - Fetches the latest `clean_data.parquet` from S3 bucket `comp585-team07-s3-bucket` before every training run.
    - Dynamically splits data into 80% Train and 20% Test sets to ensure fresh evaluation.
    - Handles missing `rating` columns by falling back to `minutes_watched` or filling with NaNs.
  - Interaction score = explicit `rating` (1–5) when available, otherwise a pseudo-rating derived from `minutes_watched` (capped at 120 min and scaled to 1–5).
  - **Hybrid similarity** = 0.7 × collaborative cosine (user–item matrix) + 0.3 × content cosine (movie metadata from the merged dataset: genres, language, status, numeric features, etc.).
  - Keeps Top‑K neighbors per item (default K=100).
  - Popularity fallback ensures 20 results even for cold-start users.
- **Inference:** For a user, we score candidates by summing neighbor-similarity × user’s interaction score over the user’s seen items; exclude already watched items; pad with popularity.

### Important Files
- `model` — code for training the recommendation model
  - `model/train_item_cf.py` — script to train the collaborative filtering version of the model (AKA as Milestone 2 CF).
  - `model/train_item_cf_ml.py` — script to train the ML version of the model (AKA as Milestone 2 ML).
  - `model/train_dual_model.py` — script to train the Dual Model (Cold/Warm).
  - `model/train_models.py` — helper script to train a selection of models above.
  - `run_model_pipeline.py` — helper script to (optionally) train and (optionally) evaluate the models.
  - `model/.data` (generated) — Merged dataset, both training and testing
  - `model/.artifacts` (generated) — model artifacts.
  - `model/.evaluation` (generated) — evaluation results.
- `service` — code for the recommendation service
  - `service/app.py` — main Flask app with endpoint definitions
  - `service/recommendation.py` — core recommendation logic (DualModelRecommender).
  - `service/.artifacts` (generated) — model artifacts.
- `tests` — data quality, unit and integration tests for the service
- `monitoring` — Kafka stream monitoring service. Is run alongside the recommendation service to collect and visualize metrics.
- `grafana` — Grafana dashboard configuration for monitoring the service.
- `prometheus` — Prometheus configuration for monitoring the service.
- `docker-compose.yml` — builds and runs the service.


## Testing
You can find pytest-based unit tests for the service in `tests/`. There are two types of tests:
- `unit`: unit tests (fast, isolated tests)
  - `tests/service`
- `integration`: integration tests (slower, tests actual service)
  - `tests/test_integration.py`

To execute test commands below, make sure to install dependencies:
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
ARTIFACT_PATH=.artifacts/model_b.pkl.gz
```

**TODO**: Instructions to download the artifacts locally.

```
pytest -m integration
```

### Run with Coverage Report
```
pytest --cov=service -m unit
```
The tests achieve 100% coverage on the service code, except for `app.py`. The latter is covered through integration tests.

## Offline Evaluation

The evaluation suite trains and benchmarks the models we ship. It now supports **evaluating the last 3 generated model versions** to track performance over time.

- **Dual Model** – A dual-model architecture specializing in:
    - **Cold Users**: Users with < 3 interactions. Uses a model trained with masked user IDs to rely on item/demographic features.
    - **Warm Users**: Users with >= 3 interactions. Uses a standard hybrid model.
    - **Router**: Automatically routes requests to the appropriate model based on user history length.

**Artifact Versioning**: Artifacts now use ISO 8601 timestamps (e.g., `YYYY-MM-DDTHH-MM-SS`) for better tracking.

### Fairness Evaluation
We now evaluate model fairness by segmenting users based on demographics:
- **Gender**: Male, Female
- **Age**: 10s, 20s, 30s, 40s, 50s, 60s, 70+
- **Occupation**: Top 5 most common occupations

Every run computes precision, recall, and NDCG at K ∈ {5, 10, 20} for:
1.  **Overall Test Set**
2.  **User History Segments** (Cold vs. Warm vs. Mixed)
3.  **Demographic Segments** (Fairness Check)

Results are written to `model/.evaluation/comparison_segmented.json`.

### Quick Start

The comparison entrypoint lives in this directory. It will train models (unless
you tell it not to), evaluate them, and print a summary table.

```bash
python model/run_model_pipeline.py
```

The first run can take several minutes because artifacts are built from scratch.
Subsequent runs reuse the artifacts in `.artifacts/` if you pass `--skip-train`.
By default, metrics are broken down by cold/warm/mixed user cohorts;
use `--no-segments` to evaluate all test users as a single group.

Evaluation JSON files are stored in `.evaluation/` unless you
override `--output-dir`. The consolidated metrics snapshot is named
`comparison_segmented.json` and includes per-model and per-segment statistics
along with Milestone 2 ML deltas vs the hybrid CF model.

### Advanced Usage

Common flags for `compare_models.py`:

- `--skip-train` – reuse existing artifacts and only run evaluation.
- `--ml-epochs`, `--ml-batch-size`, `--ml-lr` – override neural recommender
    hyperparameters when training the Milestone 2 ML model.
- `--ml-negatives` – control how many negative samples are generated per positive
    interaction when training the ML model.
- `--output-dir PATH` – store metrics in a custom directory.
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

## Cloud Integration

*Note:* The cloud service was unstable at the time of `M3_done` submission, which is why you still see local `.data` and `.artifacts` directories as placeholders. All other functionalities still work as expected.

### S3 Integration

Our service integrates with AWS S3 for data storage and retrieval. The S3 bucket structure is as follows:

- root
- |-- data
-   |-- clean_data.parquet
- -- models
-  |-- history
-   |-- model_20251205_033842.pkl.gz
-   |-- model_20251210_033842.json
-   |-- [...]
-  |-- latest
-   |-- model_a.pkl.gz
-   |-- model_a_metadata.json
-   |-- model_b.pkl.gz
-   |-- model_b_metadata.json

Where `model_a` is always the second most recent model, and `model_b` is the most recent one.

When a new model is trained, it is automatically uploaded to the S3 bucket under the `models/latest/` directory as `model_b.pkl.gz` and `model_b_metadata.json`. The previous `model_b` is renamed to `model_a`, and the previous `model_a` is archived in the `models/history/` directory with a timestamp.

Service deployment always fetches the two latest models from S3 to ensure it uses the most up-to-date recommendations.
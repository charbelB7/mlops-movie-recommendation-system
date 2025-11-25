# Movie Recommendation Service

The movie recommendation service provides movie suggestions based on user preferences.

Uses **item-based collaborative filtering (IBCF)**.
`GET /recommend/<userid>` returns a single-line CSV of up to 20 movie IDs (best first).
`GET /health` returns service status.

The service by default runs on port 8080.

## Requirements

* Docker
* Python 3.13+. If you only use Docker, the runtime is already provided through `Dockerfile`.
* Git-LFS
## Run the Service

### Using Docker

#### Windows

```
cd milestone1\
.\run.bat
```

To stop the service, use `.\stop.bat`.

#### Linux/Mac

```
cd milestone1/
chmod +x ./run.sh
./run.sh
```

To stop the service, use `./stop.sh`.

### Without Docker

```
cd milestone1/service
pip install -r requirements.txt
python ../model/train_item_cf.py --out artifacts/item_cf_artifacts.pkl.gz
python app.py
```

## How it works
- **Training:** Item-based Collaborative Filtering (IBCF) computed from the **final merged dataset** `clean_data.(parquet|csv)`.
  - Interaction score = explicit `rating` (1–5) when available, otherwise a pseudo-rating derived from `minutes_watched` (capped at 120 min and scaled to 1–5).
  - **Hybrid similarity** = 0.7 × collaborative cosine (user–item matrix) + 0.3 × content cosine (movie metadata from the merged dataset: genres, language, status, numeric features, etc.).
  - Keeps Top‑K neighbors per item (default K=100).
  - Popularity fallback ensures 20 results even for cold-start users.
- **Inference:** For a user, we score candidates by summing neighbor-similarity × user’s interaction score over the user’s seen items; exclude already watched items; pad with popularity.

## Relevant Files
- `milestone1/model/train_item_cf.py` — training script (IBCF + metadata hybrid)
- `milestone1/model/data/clean_data.*` — final merged dataset (required)
- `milestone1/service/app.py` — Flask app (loads artifacts, serves predictions)
- `milestone1/service/artifacts/item_cf_artifacts.pkl.gz` — model artifact
- `milestone1/Dockerfile` — builds the service and **triggers training**
- `milestone1/service/requirements.txt` — Python deps
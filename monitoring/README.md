# Monitoring and Metrics Analysis

This directory contains scripts for monitoring Kafka events and analyzing recommendation metrics.

## Components

### 1. kafka_monitor_new.py

**Purpose**: Monitors Kafka stream and persists events to local files

**Features**:

- Subscribes to Kafka movielog stream
- Persists events to separate files (recommendations, watches, ratings)
- Filters watch/rating events (only for users who received recommendations)
- Hourly file rollover
- Computes relevant user/movie pairs based on:
  - Ratings ≥ 3
  - Movies watched >10 chunks
- Automatically cleans up files older than 24 hours

**Usage**:

```bash
python kafka_monitor_new.py \
  --server fall2025-comp585.cs.mcgill.ca:9092 \
  --topic movielog7 \
  --output-dir ./kafka_logs \
  --window 1000
```

**Output Files**:

- `recommendations_YYYYMMDD_HHMMSS.txt` - All recommendation events
- `watches_YYYYMMDD_HHMMSS.txt` - Movie watch events (filtered)
- `ratings_YYYYMMDD_HHMMSS.txt` - Rating events (filtered)
- `relevant_pairs_YYYYMMDD_HHMMSS.txt` - User/movie pairs that are relevant (watched or rated well)

### 2. Service Logging (app.py)

**Purpose**: Logs recommendation requests with version information

**Features**:

- Logs each recommendation request to a shared file
- Includes: timestamp, user_id, service_version, recommended_movies

**Log Format** (CSV):

```
2025-12-05T14:30:25.123456,123,1.0.0,movie1,movie2,movie3,...
```

**Configuration**:
Set environment variable `RECOMMENDATION_LOG_FILE` (default: `./recommendation_requests.log`)

### 3. analyze_metrics.py

**Purpose**: On-call script to analyze recommendation effectiveness by service version

**Features**:

- Calculates precision and recall per service version
- Uses data from both Kafka logs and service logs
- Analyzes time window: 24h ago to 3h ago (configurable)
- Differentiates metrics by service version

**Metrics Calculated**:

- **Precision**: What fraction of recommendations led to relevant activity?
  - `positive_recommendations / total_recommendations`
  - "Positive" = at least one recommended movie was watched/rated well
- **Recall**: Of users who engaged with content, what fraction found it in recommendations?
  - `positive_recommendations / users_with_activity`
  - Only counts activity after user received first recommendation

**Usage**:

```bash
# Basic usage
python analyze_metrics.py

# Custom parameters
python analyze_metrics.py \
  --kafka-logs ./kafka_logs \
  --service-log ./recommendation_requests.log \
  --output ./metrics_report.txt \
  --lookback 24 \
  --exclude-recent 3
```

**Example Output**:

```
================================================================================
RECOMMENDATION METRICS ANALYSIS
================================================================================
Metrics Report Generated: 2025-12-05T15:30:00.000000
Analysis Period: 2025-12-04T15:30:00 to 2025-12-05T12:30:00
Lookback: 24 hours, Excluding recent: 3 hours

--------------------------------------------------------------------------------

Service Version: 1.0.0
  Total Recommendations: 5000
  Positive Recommendations: 1250
  Users with Activity: 800
  Precision: 0.2500
  Recall: 1.5625
--------------------------------------------------------------------------------

Service Version: 2.0.0
  Total Recommendations: 3000
  Positive Recommendations: 900
  Users with Activity: 600
  Precision: 0.3000
  Recall: 1.5000
--------------------------------------------------------------------------------
```

## Workflow

### Setup

1. Start the Kafka monitor (runs continuously):

```bash
python kafka_monitor_new.py
```

2. Ensure recommendation service logs are enabled (set in docker-compose or environment):

```bash
export RECOMMENDATION_LOG_FILE=/path/to/recommendation_requests.log
```

### Analysis

Run the metrics analyzer on-call when you need a report:

```bash
python analyze_metrics.py --output ./latest_metrics.txt
```

### Docker Integration

To run the Kafka monitor in Docker, update `monitoring/Dockerfile`:

```dockerfile
CMD ["python", "kafka_monitor_new.py"]
```

For the recommendation service, ensure the log file is mounted as a volume in `docker-compose.yml`:

```yaml
volumes:
  - ./logs:/logs
environment:
  - RECOMMENDATION_LOG_FILE=/logs/recommendation_requests.log
```

## Files Generated

### Kafka Logs Directory (./kafka_logs/)

- Hourly event files for recommendations, watches, ratings
- Relevant pairs computed each hour
- Auto-cleanup after 24 hours

### Service Log (./recommendation_requests.log)

- Append-only log of all recommendation requests
- Multiple service instances append to same file
- Manual cleanup recommended periodically

### Metrics Reports

- Generated on-demand by analyze_metrics.py
- Can be saved to any location with `--output` flag

## Notes

- **Time Windows**: The 3-hour exclusion allows time for users to watch/rate content after receiving recommendations
- **Version Tracking**: Only works if service logs are available; falls back to Kafka logs without version info
- **Concurrency**: Multiple service instances can safely append to the same log file
- **Activity Filtering**: Only counts user activity that occurs AFTER their first recommendation

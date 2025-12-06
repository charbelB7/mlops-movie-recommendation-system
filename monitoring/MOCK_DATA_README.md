# Mock Data Test Results

## Generated Mock Files

### 1. Kafka Logs (`monitoring/monitoring_logs/`)

**recommendations_20251205_180000.txt**

- 6 recommendation events for users 100, 101, 102, 103, 104
- Each recommendation contains 20 movies

**watches_20251205_180000.txt**

- User 100: Watched inception+2010 (12 chunks), the+dark+knight+2008 (4 chunks)
- User 101: Watched the+avengers+2012 (3 chunks) - not enough for relevance
- User 102: Watched star+wars+1977 (12 chunks), empire+strikes+back+1980 (1 chunk)
- User 103: Watched random+movie+2020 (2 chunks) - not in recommendations
- User 104: Watched jurassic+park+1993 (12 chunks)

**ratings_20251205_180000.txt**

- User 100: Rated inception+2010=5, the+dark+knight+2008=4
- User 101: Rated the+avengers+2012=3
- User 102: Rated star+wars+1977=5, empire+strikes+back+1980=4
- User 103: Rated random+movie+2020=2 (low rating, not relevant)
- User 104: Rated jurassic+park+1993=5

**relevant_pairs_20251205_190000.txt**
Computed relevant pairs (rating ≥3 OR >10 chunks watched):

- 100,inception+2010 ✓ (12 chunks + rating 5)
- 100,the+dark+knight+2008 ✓ (rating 4, but only 4 chunks)
- 101,the+avengers+2012 ✓ (rating 3)
- 102,star+wars+1977 ✓ (12 chunks + rating 5)
- 102,empire+strikes+back+1980 ✓ (rating 4)
- 104,jurassic+park+1993 ✓ (12 chunks + rating 5)

### 2. Service Log (`service/recommendation_requests.log`)

6 recommendations with version information:

- User 100 (18:00) - Version 1.0.0 - recommended inception+2010 ✓
- User 101 (18:05) - Version 2.0.0 - recommended the+avengers+2012 ✓
- User 102 (18:10) - Version 2.0.0 - recommended star+wars+1977, empire+strikes+back+1980 ✓
- User 103 (18:15) - Version 1.0.0 - recommended lord+of+the+rings (not watched/rated well)
- User 100 (18:20) - Version 1.0.0 - recommended inception+2010 again ✓
- User 104 (18:25) - Version 2.0.0 - recommended jurassic+park+1993 ✓

## Test Results

### Metrics Analysis Output

**Version 1.0.0:**

- Total Recommendations: 3 (users 100, 103, 100)
- Positive Recommendations: 2 (inception appeared in both for user 100)
- Users with Activity: 1 (only user 100)
- Precision: 0.6667 (2/3 - 66.7% of recommendations had relevant movies)
- Recall: 2.0000 (2/1 - both positive recs for 1 active user)

**Version 2.0.0:**

- Total Recommendations: 3 (users 101, 102, 104)
- Positive Recommendations: 3 (all had relevant movies)
- Users with Activity: 3 (all three users were active)
- Precision: 1.0000 (3/3 - 100% had relevant movies)
- Recall: 1.0000 (3/3 - all active users found content in recommendations)

## Interpretation

The mock data shows:

1. **Version 2.0.0 performs better** - 100% precision vs 66.7% for v1.0.0
2. User 103's recommendation from v1.0.0 didn't lead to relevant activity (watched a different movie with low rating)
3. Both users served by v1.0.0 were the same user (100), showing 2 positive recommendations but only 1 unique active user
4. Version 2.0.0 had perfect performance - all recommendations led to relevant viewing/rating activity

## To Run Tests

```bash
# Basic run (console output only)
python monitoring/analyze_metrics.py \
  --kafka-logs monitoring/monitoring_logs \
  --service-log service/recommendation_requests.log \
  --lookback 24 \
  --exclude-recent 0

# Save to file
python monitoring/analyze_metrics.py \
  --kafka-logs monitoring/monitoring_logs \
  --service-log service/recommendation_requests.log \
  --output monitoring/metrics_report.txt \
  --lookback 24 \
  --exclude-recent 0
```

Note: Using `--exclude-recent 0` for testing to include all data. In production, use `--exclude-recent 3` to allow time for users to act on recommendations.

import json
import os
from datetime import datetime, timezone, timedelta
import glob

LOG_DIR = "recommendation_logs"
BATCH_SIZE = 50
RETENTION_DAYS = 7
recommendation_batch = []

def _ensure_log_dir_exists():
    """Ensures the log directory exists."""
    if not os.path.exists(LOG_DIR):
        os.makedirs(LOG_DIR)

def log_recommendation_response(recs: list, service_name: str, service_version: str):
    """
    Logs a recommendation response body. If the batch size is reached,
    it writes the batch to a JSON file.
    """
    _ensure_log_dir_exists()
    response_body = {
        "recommendations": recs,
        "service_name": service_name,
        "service_version": service_version,
        "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    }
    recommendation_batch.append(response_body)

    if len(recommendation_batch) >= BATCH_SIZE:
        _write_batch_to_file()
        cleanup_old_logs()

def _write_batch_to_file():
    """Writes the current batch of recommendations to a JSON file."""
    if not recommendation_batch:
        return

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    filename = os.path.join(LOG_DIR, f"recommendations_{timestamp}.json")

    with open(filename, "w") as f:
        json.dump(recommendation_batch, f, indent=4)

    recommendation_batch.clear()

def flush_recommendation_logs():
    """Flushes any remaining recommendations in the batch to a file."""
    _write_batch_to_file()

def cleanup_old_logs():
    """Clean up old provenance log files based on retention policy"""
    try:
        # Get all monitoring report files
        pattern = os.path.join(LOG_DIR, "recommendations_*.json")
        files = glob.glob(pattern)

        if not files:
            return

        # Sort by modification time (oldest first)
        files.sort(key=os.path.getmtime)

        # Delete files older than retention_days
        cutoff_time = datetime.now() - timedelta(days=RETENTION_DAYS)
        deleted_count = 0

        for file_path in files:
            file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
            if file_time < cutoff_time:
                os.remove(file_path)
                deleted_count += 1
                print(f"[{datetime.now()}] Deleted old log file: {os.path.basename(file_path)}")

        if deleted_count > 0:
            print(f"[{datetime.now()}] Cleanup completed: {deleted_count} files deleted")

    except Exception as e:
        print(f"[{datetime.now()}] Error during cleanup: {e}")

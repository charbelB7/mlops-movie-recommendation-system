"""
Kafka Stream Monitor for Service Availability and Online Model Quality

This monitors the Kafka stream (movielog7) to track:
1. Service Availability: Are users actually using our recommendations?
2. Online Model Quality: Precision/Recall/NDCG based on actual user behavior

Exports metrics to JSON files for reporting.
"""

import re
import json
import time
import argparse
from datetime import datetime, timedelta
from collections import defaultdict, deque
from kafka import KafkaConsumer
from flask import Flask, Response
from prometheus_client import Counter, Gauge, generate_latest, CONTENT_TYPE_LATEST
import threading
import os
import glob

# Prometheus metrics for Grafana
KAFKA_RECOMMENDATIONS_TOTAL = Counter('kafka_recommendations_total', 'Total recommendation requests seen in Kafka')
KAFKA_MOVIE_WATCHES = Counter('kafka_movie_watches_total', 'Total movie watches from Kafka', ['movie_id'])
KAFKA_RATINGS = Counter('kafka_ratings_total', 'Total ratings from Kafka', ['rating'])
ONLINE_PRECISION = Gauge('online_precision_at_20', 'Online Precision@20 from Kafka')
ONLINE_RECALL = Gauge('online_recall_at_20', 'Online Recall@20 from Kafka')
ONLINE_NDCG = Gauge('online_ndcg_at_20', 'Online NDCG@20 from Kafka')

class KafkaMonitor:
    def __init__(self, kafka_server='fall2025-comp585.cs.mcgill.ca:9092', topic='movielog7', output_dir='./monitoring_logs', 
                 retention_days=7, max_files=100):
        self.kafka_server = kafka_server
        self.topic = topic
        self.output_dir = output_dir
        self.retention_days = retention_days
        self.max_files = max_files
        os.makedirs(output_dir, exist_ok=True)
        
        # Regex patterns for Kafka stream
        self.movie_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?),(\d+),GET /data/m/(.+?)/(\d+)\.mpg"
        )
        self.rating_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?),(\d+),GET /rate/(.+?)=(\d+)"
        )
        self.recommendation_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?\.\d+),(\d+),recommendation request (.+), status (\d+), result: (.+), (\d+)(\s*\w*)?"
        )
        
        # Track user behavior for online evaluation
        self.user_recommendations = defaultdict(list)  # {user_id: [rec1, rec2, ...]}
        self.user_watched = defaultdict(lambda : defaultdict(int))  # {user_id: {movie_id: {max_frame}}}
        self.user_ratings = defaultdict(dict)  # {user_id: {movie_id: rating}}
        
        # Frame threshold for considering a movie "watched" (relevant for metrics)
        self.watch_threshold = 20  # minimum frames to count as relevant
        
        # Metrics window (last 1000 users)
        self.recent_users = deque(maxlen=1000)
        
        # Stats for availability monitoring
        self.stats = {
            'total_recommendations': 0,
            'total_watches': 0,
            'total_ratings': 0,
            'unique_users': set(),
            'unique_movies_recommended': set(),
            'unique_movies_watched': set(),
            'start_time': datetime.now().isoformat()
        }
        
    def parse_kafka_message(self, message):
        """Parse a Kafka message and extract event data"""
        try:
            text = message.value.decode('utf-8')
            
            # Check for recommendation request
            rec_match = self.recommendation_pattern.match(text)
            if rec_match:
                timestamp, user_id, algo, status, result, duration, unit = rec_match.groups()
                if status == '200':
                    # Parse recommendation list
                    recs = [r.strip() for r in result.split(',') if r.strip()]
                    # Extract numeric value only (in case unit is attached)
                    duration_value = int(re.search(r'\d+', duration).group()) if duration else 0
                    return {
                        'type': 'recommendation',
                        'timestamp': timestamp,
                        'user_id': int(user_id),
                        'recommendations': recs,
                        'duration_ms': duration_value
                    }
            
            # Check for movie watch
            movie_match = self.movie_pattern.match(text)
            if movie_match:
                timestamp, user_id, movie_id, frame = movie_match.groups()
                return {
                    'type': 'watch',
                    'timestamp': timestamp,
                    'user_id': int(user_id),
                    'movie_id': movie_id,
                    'frame': int(frame)
                }
            
            # Check for rating
            rating_match = self.rating_pattern.match(text)
            if rating_match:
                timestamp, user_id, movie_id, rating = rating_match.groups()
                return {
                    'type': 'rating',
                    'timestamp': timestamp,
                    'user_id': int(user_id),
                    'movie_id': movie_id,
                    'rating': int(rating)
                }
                
        except Exception as e:
            print(f"Error parsing message: {e}")
        
        return None
    
    def process_event(self, event):
        """Process a parsed Kafka event"""
        if not event:
            return
        
        event_type = event['type']
        user_id = event['user_id']
        
        if event_type == 'recommendation':
            # Track recommendation
            self.user_recommendations[user_id] = event['recommendations']
            self.recent_users.append(user_id)
            self.stats['total_recommendations'] += 1
            self.stats['unique_users'].add(user_id)
            self.stats['unique_movies_recommended'].update(event['recommendations'])
            KAFKA_RECOMMENDATIONS_TOTAL.inc()
            
        elif event_type == 'watch':
            # Track movie watch
            movie_id = event['movie_id']
            frame = event['frame']
            
            old_max_frame = self.user_watched[user_id].get(movie_id, 0)
            self.user_watched[user_id][movie_id] = max(old_max_frame, frame)
            if old_max_frame == 0:
                self.stats['unique_movies_watched'].add(movie_id)
                KAFKA_MOVIE_WATCHES.labels(movie_id=movie_id).inc()
                self.stats['total_watches'] += 1
            
        elif event_type == 'rating':
            # Track rating
            movie_id = event['movie_id']
            rating = event['rating']
            self.user_ratings[user_id][movie_id] = rating
            self.stats['total_ratings'] += 1
            KAFKA_RATINGS.labels(rating=str(rating)).inc()
    
    def calculate_online_metrics(self):
        """
        Calculate online evaluation metrics (Precision, Recall, NDCG)
        based on Kafka stream data
        """
        if len(self.recent_users) == 0:
            return None
        
        precision_scores = []
        recall_scores = []
        ndcg_scores = []
        
        for user_id in set(self.recent_users):
            if user_id not in self.user_recommendations:
                continue
            
            recs = self.user_recommendations[user_id][:20]  # Top-20
            
            relevant_items = set()
            for movie_id in recs:
                # Check if watched enough frames (apply threshold)
                if movie_id in self.user_watched[user_id]:
                    if self.user_watched[user_id][movie_id] >= self.watch_threshold:
                        relevant_items.add(movie_id)
                # Check if rated highly
                elif movie_id in self.user_ratings[user_id]:
                    if self.user_ratings[user_id][movie_id] >= 3 or self.user_ratings[user_id][movie_id] is None:
                        relevant_items.add(movie_id)
                    else : # if rated poorly, discard from relevant items
                        relevant_items.discard(movie_id)
            
            # Calculate Precision@20
            if len(recs) > 0:
                precision = len(relevant_items) / len(recs)
                precision_scores.append(precision)
            
            # Calculate Recall@20 (need all relevant items for user)
            all_relevant = set()
            for movie_id, max_frame in self.user_watched[user_id].items():
                if max_frame >= self.watch_threshold:
                    all_relevant.add(movie_id)
            for movie_id, rating in self.user_ratings[user_id].items():
                if rating >= 4:
                    all_relevant.add(movie_id)
            
            if len(all_relevant) > 0:
                recall = len(relevant_items) / len(all_relevant)
                recall_scores.append(recall)
            
            # Calculate NDCG@20
            dcg = 0.0
            idcg = 0.0
            for i, movie_id in enumerate(recs):
                # Relevance score: 1 if relevant, 0 otherwise
                rel = 1 if movie_id in relevant_items else 0
                dcg += rel / (i + 2)  # log2(i+2) approximation
            
            # Ideal DCG (all relevant items first)
            for i in range(min(len(all_relevant), 20)):
                idcg += 1 / (i + 2)
            
            if idcg > 0:
                ndcg = dcg / idcg
                ndcg_scores.append(ndcg)
        
        # Calculate averages
        metrics = {
            'precision_at_20': sum(precision_scores) / len(precision_scores) if precision_scores else 0.0,
            'recall_at_20': sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
            'ndcg_at_20': sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0,
            'num_users_evaluated': len(set(self.recent_users)),
            'timestamp': datetime.now().isoformat()
        }
        
        # Update Prometheus gauges
        ONLINE_PRECISION.set(metrics['precision_at_20'])
        ONLINE_RECALL.set(metrics['recall_at_20'])
        ONLINE_NDCG.set(metrics['ndcg_at_20'])
        
        return metrics
    
    def cleanup_old_logs(self):
        """Clean up old monitoring log files based on retention policy"""
        try:
            # Get all monitoring report files
            pattern = os.path.join(self.output_dir, "monitoring_report_*.json")
            files = glob.glob(pattern)
            
            if not files:
                return
            
            # Sort by modification time (oldest first)
            files.sort(key=os.path.getmtime)
            
            # Delete files older than retention_days
            cutoff_time = datetime.now() - timedelta(days=self.retention_days)
            deleted_count = 0
            
            for file_path in files:
                file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
                if file_time < cutoff_time:
                    os.remove(file_path)
                    deleted_count += 1
                    print(f"[{datetime.now()}] Deleted old log file: {os.path.basename(file_path)}")
            
            # If still too many files, keep only the most recent max_files
            remaining_files = glob.glob(pattern)
            if len(remaining_files) > self.max_files:
                remaining_files.sort(key=os.path.getmtime)
                excess_count = len(remaining_files) - self.max_files
                
                for file_path in remaining_files[:excess_count]:
                    os.remove(file_path)
                    deleted_count += 1
                    print(f"[{datetime.now()}] Deleted excess log file: {os.path.basename(file_path)}")
            
            if deleted_count > 0:
                print(f"[{datetime.now()}] Cleanup completed: {deleted_count} files deleted")
                
        except Exception as e:
            print(f"[{datetime.now()}] Error during cleanup: {e}")
    
    def export_metrics(self):
        """Export metrics to JSON file"""
        online_metrics = self.calculate_online_metrics()
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'service_availability': {
                'total_recommendations': self.stats['total_recommendations'],
                'total_watches': self.stats['total_watches'],
                'total_ratings': self.stats['total_ratings'],
                'unique_users': len(self.stats['unique_users']),
                'unique_movies_recommended': len(self.stats['unique_movies_recommended']),
                'unique_movies_watched': len(self.stats['unique_movies_watched']),
                'uptime_since': self.stats['start_time']
            },
            'online_model_quality': online_metrics
        }
        
        # Write to JSON file
        output_file = os.path.join(self.output_dir, f"monitoring_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"[{datetime.now()}] Exported metrics to {output_file}")
        print(f"  - Recommendations: {self.stats['total_recommendations']}")
        print(f"  - Online Precision@20: {online_metrics['precision_at_20']:.4f}" if online_metrics else "  - No online metrics yet")
        
        # Clean up old logs after each export
        self.cleanup_old_logs()
        
        return report
    
    def run(self, export_interval=900):
        """
        Start monitoring Kafka stream
        
        Args:
            export_interval: How often to export metrics to JSON (seconds)
        """
        print(f"Starting Kafka monitor on {self.kafka_server}, topic: {self.topic}")
        print(f"Exporting metrics every {export_interval} seconds to {self.output_dir}")
        
        # Start export thread
        def export_loop():
            while True:
                time.sleep(export_interval)
                self.export_metrics()
        
        export_thread = threading.Thread(target=export_loop, daemon=True)
        export_thread.start()
        
        # Consume Kafka messages
        consumer = KafkaConsumer(
            self.topic,
            bootstrap_servers=self.kafka_server,
            auto_offset_reset='latest',  # Start from latest messages
            enable_auto_commit=True,
            group_id='monitoring_group',
            value_deserializer=lambda x: x
        )
        
        print("Connected to Kafka. Monitoring stream...")
        
        for message in consumer:
            event = self.parse_kafka_message(message)
            self.process_event(event)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Monitor Kafka stream for service availability and model quality')
    parser.add_argument('--output-dir', default='./monitoring_logs', help='Directory for JSON reports')
    parser.add_argument('--export-interval', type=int, default=900, help='Export interval in seconds')
    parser.add_argument('--retention-days', type=int, default=7, help='Days to keep log files (default: 7)')
    parser.add_argument('--max-files', type=int, default=100, help='Maximum number of log files to keep (default: 100)')
    
    args = parser.parse_args()
    
    monitor = KafkaMonitor(
        output_dir=args.output_dir,
        retention_days=args.retention_days,
        max_files=args.max_files
    )
    
    # Start Flask app to expose /metrics endpoint
    app = Flask(__name__)
    
    @app.route('/metrics')
    def metrics():
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)
    
    @app.route('/health')
    def health():
        return {'status': 'healthy', 'monitoring': args.topic}
    
    # Start Kafka monitoring in background thread
    monitor_thread = threading.Thread(target=monitor.run, args=(args.export_interval,), daemon=True)
    monitor_thread.start()
    
    # Run Flask app on different port (8081)
    print(f"Starting metrics server on port 8081")
    app.run(host='0.0.0.0', port=8081)


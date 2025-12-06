"""
Metrics Analysis Script

Analyzes recommendation effectiveness by calculating precision and recall metrics,
differentiated by service version. This script is run on-call to generate reports.

Reads from:
- Kafka event logs (recommendations, watches, ratings, relevant_pairs)
- Service recommendation logs (to get version information)

Outputs:
- Metrics report with precision/recall per service version
"""

import re
import argparse
import glob
import os
from datetime import datetime, timedelta
from collections import defaultdict


class MetricsAnalyzer:
    def __init__(self, kafka_logs_dir='./kafka_logs', service_log_file='./recommendation_requests.log'):
        self.kafka_logs_dir = kafka_logs_dir
        self.service_log_file = service_log_file
        
        # Regex patterns for parsing
        self.recommendation_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?\.\d+),(\d+),recommendation request (.+), status (\d+), result: (.+), (\d+)(\s*\w*)?"
        )
        
    def load_relevant_pairs(self, lookback_hours=24):
        """
        Load all relevant user/movie pairs from the past N hours
        
        Returns:
            set of (user_id, movie_id) tuples
        """
        cutoff = datetime.now() - timedelta(hours=lookback_hours)
        relevant_pairs_files = glob.glob(os.path.join(self.kafka_logs_dir, 'relevant_pairs_*.txt'))
        
        all_pairs = set()
        
        for pairs_file in relevant_pairs_files:
            try:
                file_timestamp_str = os.path.basename(pairs_file).replace('relevant_pairs_', '').replace('.txt', '')
                file_timestamp = datetime.strptime(file_timestamp_str, '%Y%m%d_%H%M%S')
                
                if file_timestamp < cutoff:
                    continue
                
                with open(pairs_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            user_id, movie_id = line.split(',')
                            all_pairs.add((int(user_id), movie_id))
            except Exception as e:
                print(f"Warning: Error processing {pairs_file}: {e}")
        
        return all_pairs
    
    def load_service_recommendations(self, lookback_hours=24, exclude_recent_hours=3):
        """
        Load recommendation requests from service log file
        
        Returns:
            dict mapping (user_id, timestamp_str) -> (service_version, [movie_ids])
        """
        if not os.path.exists(self.service_log_file):
            print(f"Warning: Service log file not found: {self.service_log_file}")
            return {}
        
        cutoff_old = datetime.now() - timedelta(hours=lookback_hours)
        cutoff_recent = datetime.now() - timedelta(hours=exclude_recent_hours)
        
        recommendations = {}  # {(user_id, timestamp): (version, movies)}
        
        try:
            with open(self.service_log_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        parts = line.strip().split(',')
                        if len(parts) < 3:
                            continue
                        
                        timestamp_str = parts[0]
                        user_id = int(parts[1])
                        version = parts[2]
                        movies = parts[3:] if len(parts) > 3 else []
                        
                        # Parse timestamp
                        timestamp = datetime.fromisoformat(timestamp_str)
                        
                        # Filter by time window (24h ago to 3h ago)
                        if timestamp < cutoff_old or timestamp >= cutoff_recent:
                            continue
                        
                        recommendations[(user_id, timestamp_str)] = (version, movies)
                        
                    except Exception as e:
                        # Skip malformed lines
                        continue
        except Exception as e:
            print(f"Error reading service log: {e}")
        
        return recommendations
    
    def load_kafka_recommendations(self, lookback_hours=24, exclude_recent_hours=3):
        """
        Load recommendations from Kafka logs (fallback if service logs unavailable)
        
        Returns:
            list of (user_id, timestamp, [movie_ids])
        """
        cutoff_old = datetime.now() - timedelta(hours=lookback_hours)
        cutoff_recent = datetime.now() - timedelta(hours=exclude_recent_hours)
        
        recommendation_files = glob.glob(os.path.join(self.kafka_logs_dir, 'recommendations_*.txt'))
        
        recommendations = []
        
        for rec_file in recommendation_files:
            try:
                file_timestamp_str = os.path.basename(rec_file).replace('recommendations_', '').replace('.txt', '')
                file_timestamp = datetime.strptime(file_timestamp_str, '%Y%m%d_%H%M%S')
                
                # Only process files from lookback window
                if file_timestamp < cutoff_old or file_timestamp >= cutoff_recent:
                    continue
                
                with open(rec_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        rec_match = self.recommendation_pattern.search(line)
                        if rec_match:
                            timestamp_str, user_id, algo, status, result, duration, unit = rec_match.groups()
                            if status == '200':
                                user_id_int = int(user_id)
                                movie_ids = [r.strip() for r in result.split(',') if r.strip()]
                                
                                try:
                                    timestamp = datetime.fromisoformat(timestamp_str.replace('T', ' '))
                                    if cutoff_old <= timestamp < cutoff_recent:
                                        recommendations.append((user_id_int, timestamp_str, movie_ids))
                                except:
                                    pass
            except Exception as e:
                print(f"Warning: Error processing {rec_file}: {e}")
        
        return recommendations
    
    def calculate_metrics(self, lookback_hours=24, exclude_recent_hours=3):
        """
        Calculate precision and recall metrics per service version
        
        Args:
            lookback_hours: How far back to look for data (default: 24)
            exclude_recent_hours: Exclude recent hours to allow for user activity (default: 3)
        
        Returns:
            dict with metrics per version
        """
        print(f"Loading relevant pairs from past {lookback_hours} hours...")
        relevant_pairs = self.load_relevant_pairs(lookback_hours)
        print(f"Found {len(relevant_pairs)} relevant user/movie pairs")
        
        print(f"\nLoading service recommendations (from {lookback_hours}h ago to {exclude_recent_hours}h ago)...")
        service_recs = self.load_service_recommendations(lookback_hours, exclude_recent_hours)
        
        # If no service logs, fall back to Kafka logs
        use_service_logs = len(service_recs) > 0
        
        if not use_service_logs:
            print("No service logs found, using Kafka logs (no version differentiation)")
            kafka_recs = self.load_kafka_recommendations(lookback_hours, exclude_recent_hours)
            print(f"Found {len(kafka_recs)} recommendations from Kafka logs")
        else:
            print(f"Found {len(service_recs)} recommendations from service logs")
        
        # Calculate metrics per version
        metrics_by_version = defaultdict(lambda: {
            'total_recommendations': 0,
            'positive_recommendations': 0,
            'users_with_activity': set()
        })
        
        if use_service_logs:
            for (user_id, timestamp), (version, movies) in service_recs.items():
                metrics = metrics_by_version[version]
                metrics['total_recommendations'] += 1
                
                # Check if any recommended movie is in relevant pairs
                is_positive = any((user_id, movie) in relevant_pairs for movie in movies)
                if is_positive:
                    metrics['positive_recommendations'] += 1
                
                # Check if user has ANY activity
                user_has_activity = any(user_id == uid for uid, _ in relevant_pairs)
                if user_has_activity:
                    metrics['users_with_activity'].add(user_id)
        else:
            # Use Kafka logs without version differentiation
            version = 'unknown'
            metrics = metrics_by_version[version]
            
            for user_id, timestamp, movies in kafka_recs:
                metrics['total_recommendations'] += 1
                
                # Check if any recommended movie is in relevant pairs
                is_positive = any((user_id, movie) in relevant_pairs for movie in movies)
                if is_positive:
                    metrics['positive_recommendations'] += 1
                
                # Check if user has ANY activity
                user_has_activity = any(user_id == uid for uid, _ in relevant_pairs)
                if user_has_activity:
                    metrics['users_with_activity'].add(user_id)
        
        # Calculate precision and recall for each version
        results = {}
        for version, metrics in metrics_by_version.items():
            total_recs = metrics['total_recommendations']
            positive_recs = metrics['positive_recommendations']
            users_with_activity = len(metrics['users_with_activity'])
            
            precision = positive_recs / total_recs if total_recs > 0 else 0.0
            recall = positive_recs / users_with_activity if users_with_activity > 0 else 0.0
            
            results[version] = {
                'total_recommendations': total_recs,
                'positive_recommendations': positive_recs,
                'users_with_activity': users_with_activity,
                'precision': precision,
                'recall': recall
            }
        
        return results
    
    def generate_report(self, output_file=None, lookback_hours=24, exclude_recent_hours=3):
        """
        Generate and save metrics report
        """
        print("=" * 80)
        print("RECOMMENDATION METRICS ANALYSIS")
        print("=" * 80)
        
        metrics = self.calculate_metrics(lookback_hours, exclude_recent_hours)
        
        # Generate report
        now = datetime.now()
        cutoff_old = now - timedelta(hours=lookback_hours)
        cutoff_recent = now - timedelta(hours=exclude_recent_hours)
        
        report_lines = []
        report_lines.append(f"Metrics Report Generated: {now.isoformat()}")
        report_lines.append(f"Analysis Period: {cutoff_old.isoformat()} to {cutoff_recent.isoformat()}")
        report_lines.append(f"Lookback: {lookback_hours} hours, Excluding recent: {exclude_recent_hours} hours")
        report_lines.append("")
        report_lines.append("-" * 80)
        
        # Sort versions for consistent output
        sorted_versions = sorted(metrics.keys())
        
        for version in sorted_versions:
            m = metrics[version]
            report_lines.append(f"\nService Version: {version}")
            report_lines.append(f"  Total Recommendations: {m['total_recommendations']}")
            report_lines.append(f"  Positive Recommendations: {m['positive_recommendations']}")
            report_lines.append(f"  Users with Activity: {m['users_with_activity']}")
            report_lines.append(f"  Precision: {m['precision']:.4f}")
            report_lines.append(f"  Recall: {m['recall']:.4f}")
            report_lines.append("-" * 80)
        
        report_text = "\n".join(report_lines)
        
        # Print to console
        print("\n" + report_text)
        
        # Save to file if specified
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"\nReport saved to: {output_file}")
        
        return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Analyze recommendation metrics with version differentiation'
    )
    parser.add_argument('--kafka-logs', default='./kafka_logs',
                        help='Directory containing Kafka event logs (default: ./kafka_logs)')
    parser.add_argument('--service-log', default='./recommendation_requests.log',
                        help='Service recommendation log file (default: ./recommendation_requests.log)')
    parser.add_argument('--output', '-o', default=None,
                        help='Output file for report (default: print to console only)')
    parser.add_argument('--lookback', type=int, default=24,
                        help='Hours to look back for analysis (default: 24)')
    parser.add_argument('--exclude-recent', type=int, default=3,
                        help='Hours to exclude from recent activity (default: 3)')
    
    args = parser.parse_args()
    
    analyzer = MetricsAnalyzer(
        kafka_logs_dir=args.kafka_logs,
        service_log_file=args.service_log
    )
    
    analyzer.generate_report(
        output_file=args.output,
        lookback_hours=args.lookback,
        exclude_recent_hours=args.exclude_recent
    )

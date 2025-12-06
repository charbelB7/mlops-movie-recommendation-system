"""
Kafka Stream Monitor with Selective Persistence

Subscribes to the Kafka stream and persists events to local text files with filtering:
- All recommendation events are persisted
- Watch/rating events are only persisted if the user received a recommendation (regardless of movie)
- Files are rolled over every hour with precision and recall calculation
- Separate files for recommendations, watches, and ratings
"""

import re
import argparse
from kafka import KafkaConsumer
from datetime import datetime, timedelta
from collections import deque, defaultdict
import os
import glob


class PersistentKafkaMonitor:
    def __init__(self, kafka_server='fall2025-comp585.cs.mcgill.ca:9092', topic='movielog7', 
                 output_dir='./monitoring_logs', recommendation_window=1000):
        self.kafka_server = kafka_server
        self.topic = topic
        self.output_dir = output_dir
        self.recommendation_window = recommendation_window
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Regex patterns for parsing Kafka events
        self.movie_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?),(\d+),GET /data/m/(.+?)/(\d+)\.mpg"
        )
        self.rating_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?),(\d+),GET /rate/(.+?)=(\d+)"
        )
        self.recommendation_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?\.\d+),(\d+),recommendation request (.+), status (\d+), result: (.+), (\d+)(\s*\w*)?"
        )
        
        # Track recent recommendations: set of user_ids who received recommendations
        # Using deque to maintain order and limit size
        self.recent_recommendation_users = deque(maxlen=recommendation_window)
        self.recommendation_user_set = set()  # Fast lookup for users
        
        # Current output files (separate for each type)
        self.current_recommendation_file = None
        self.current_watch_file = None
        self.current_rating_file = None
        self.current_hour = None
    
    def get_output_filename(self, event_type):
        """Generate output filename based on current hour and event type"""
        now = datetime.now()
        timestamp = now.strftime('%Y%m%d_%H%M%S')
        return os.path.join(self.output_dir, f"{event_type}_{timestamp}.txt")
    
    def ensure_output_files(self):
        """Ensure we're writing to the correct hourly files"""
        now = datetime.now()
        current_hour = now.strftime('%Y%m%d_%H')
        
        if current_hour != self.current_hour:
            # Perform rollover analytics before closing files
            if self.current_hour is not None:
                self.perform_rollover_analytics()
            
            # Close previous files if open
            if self.current_recommendation_file:
                self.current_recommendation_file.close()
                print(f"[{datetime.now()}] Closed recommendations file")
            if self.current_watch_file:
                self.current_watch_file.close()
                print(f"[{datetime.now()}] Closed watches file")
            if self.current_rating_file:
                self.current_rating_file.close()
                print(f"[{datetime.now()}] Closed ratings file")
            
            # Open new files
            rec_file = self.get_output_filename('recommendations')
            watch_file = self.get_output_filename('watches')
            rating_file = self.get_output_filename('ratings')
            
            self.current_recommendation_file = open(rec_file, 'a', encoding='utf-8')
            self.current_watch_file = open(watch_file, 'a', encoding='utf-8')
            self.current_rating_file = open(rating_file, 'a', encoding='utf-8')
            
            self.current_hour = current_hour
            print(f"[{datetime.now()}] Opened new hourly files for {current_hour}")
            
            # Clean up old files
            self.cleanup_old_files()
    
    def update_recommendation_tracking(self, user_id, movie_ids):
        """
        Update the recent recommendations tracking
        
        Args:
            user_id: User ID from recommendation event
            movie_ids: List of movie IDs that were recommended (stored for precision calculation)
        """
        # Add user to deque (automatically removes oldest if at maxlen)
        self.recent_recommendation_users.append(user_id)
        
        # Rebuild the set from the deque for fast lookup
        # This ensures we only track users that are still in the window
        self.recommendation_user_set = set(self.recent_recommendation_users)
    
    def should_persist_event(self, event_type, user_id, movie_id):
        """
        Determine if a watch/rating event should be persisted
        
        Args:
            event_type: 'watch' or 'rating'
            user_id: User ID
            movie_id: Movie ID (unused but kept for consistency)
        
        Returns:
            True if event should be persisted, False otherwise
        """
        if event_type == 'recommendation':
            return True
        
        # For watch/rating events, check if user has received a recommendation
        return user_id in self.recommendation_user_set
    
    def perform_rollover_analytics(self):
        """
        Perform analytics during hourly rollover:
        1. Identify relevant user/movie pairs from ratings (>=3) and watches (>10 chunks)
        2. Save relevant pairs for later analysis
        """
        now = datetime.now()
        print(f"\n[{now}] Performing rollover analytics...")
        
        # Step 0: Build a mapping of user -> first recommendation timestamp
        cutoff_24h = now - timedelta(hours=24)
        recommendation_files = glob.glob(os.path.join(self.output_dir, 'recommendations_*.txt'))
        
        user_first_recommendation = {}  # {user_id: earliest_timestamp}
        
        for rec_file in recommendation_files:
            try:
                file_timestamp_str = os.path.basename(rec_file).replace('recommendations_', '').replace('.txt', '')
                file_timestamp = datetime.strptime(file_timestamp_str, '%Y%m%d_%H%M%S')
                
                # Process all recommendation files (not just 24h-3h window)
                with open(rec_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        rec_match = self.recommendation_pattern.search(line)
                        if rec_match:
                            timestamp_str, user_id, algo, status, result, duration, unit = rec_match.groups()
                            if status == '200':
                                user_id_int = int(user_id)
                                # Parse timestamp from the event
                                try:
                                    event_timestamp = datetime.fromisoformat(timestamp_str.replace('T', ' '))
                                except:
                                    # Fallback to file timestamp if parsing fails
                                    event_timestamp = file_timestamp
                                
                                if user_id_int not in user_first_recommendation:
                                    user_first_recommendation[user_id_int] = event_timestamp
                                else:
                                    user_first_recommendation[user_id_int] = min(
                                        user_first_recommendation[user_id_int], 
                                        event_timestamp
                                    )
            except Exception as e:
                print(f"[{now}] Error processing recommendation file for timestamps {rec_file}: {e}")
        
        # Step 1: Collect relevant pairs from current hour's ratings (only if after first recommendation)
        relevant_pairs = set()
        
        # Get current hour's rating file
        current_rating_file = self.get_output_filename('ratings')
        if os.path.exists(current_rating_file):
            with open(current_rating_file, 'r', encoding='utf-8') as f:
                for line in f:
                    rating_match = self.rating_pattern.search(line)
                    if rating_match:
                        timestamp_str, user_id, movie_id, rating = rating_match.groups()
                        user_id_int = int(user_id)
                        
                        # Only count if user received recommendation before this rating
                        if user_id_int in user_first_recommendation:
                            try:
                                rating_timestamp = datetime.fromisoformat(timestamp_str.replace('T', ' '))
                                if rating_timestamp >= user_first_recommendation[user_id_int]:
                                    if int(rating) >= 3:
                                        relevant_pairs.add((user_id_int, movie_id))
                            except:
                                # If timestamp parsing fails, include it anyway
                                if int(rating) >= 3:
                                    relevant_pairs.add((user_id_int, movie_id))
        
        # Step 2: Collect relevant pairs from past 24h watches (>10 chunks, only if after first recommendation)
        watch_files = glob.glob(os.path.join(self.output_dir, 'watches_*.txt'))
        
        # Count chunks per user/movie pair with timestamp tracking
        watch_events = defaultdict(list)  # {(user_id, movie_id): [timestamps...]}
        
        for watch_file in watch_files:
            # Parse timestamp from filename
            try:
                file_timestamp_str = os.path.basename(watch_file).replace('watches_', '').replace('.txt', '')
                file_timestamp = datetime.strptime(file_timestamp_str, '%Y%m%d_%H%M%S')
                
                if file_timestamp < cutoff_24h:
                    continue
                
                with open(watch_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        movie_match = self.movie_pattern.search(line)
                        if movie_match:
                            timestamp_str, user_id, movie_id, frame = movie_match.groups()
                            user_id_int = int(user_id)
                            
                            # Parse timestamp and check if after first recommendation
                            if user_id_int in user_first_recommendation:
                                try:
                                    watch_timestamp = datetime.fromisoformat(timestamp_str.replace('T', ' '))
                                    if watch_timestamp >= user_first_recommendation[user_id_int]:
                                        watch_events[(user_id_int, movie_id)].append(watch_timestamp)
                                except:
                                    # If timestamp parsing fails, include it anyway
                                    watch_events[(user_id_int, movie_id)].append(file_timestamp)
            except Exception as e:
                print(f"[{now}] Error processing watch file {watch_file}: {e}")
        
        # Add pairs with >10 chunks to relevant pairs
        for (user_id, movie_id), timestamps in watch_events.items():
            if len(timestamps) > 10:
                relevant_pairs.add((user_id, movie_id))
        
        # Step 3: Save relevant pairs to file
        timestamp_str = now.strftime('%Y%m%d_%H%M%S')
        relevant_pairs_file = os.path.join(self.output_dir, f'relevant_pairs_{timestamp_str}.txt')
        with open(relevant_pairs_file, 'w', encoding='utf-8') as f:
            for user_id, movie_id in sorted(relevant_pairs):
                f.write(f"{user_id},{movie_id}\n")
        
        print(f"[{now}] Saved {len(relevant_pairs)} relevant pairs to {relevant_pairs_file}")
        print(f"[{now}] Rollover analytics completed. Run analyze_metrics.py to compute precision/recall.\n")
    
    def cleanup_old_files(self):
        """Delete files older than 24 hours"""
        now = datetime.now()
        cutoff = now - timedelta(hours=24)
        
        # Patterns for all file types
        patterns = [
            'recommendations_*.txt',
            'watches_*.txt',
            'ratings_*.txt',
            'relevant_pairs_*.txt'
        ]
        
        deleted_count = 0
        for pattern in patterns:
            files = glob.glob(os.path.join(self.output_dir, pattern))
            for file_path in files:
                try:
                    # Parse timestamp from filename
                    basename = os.path.basename(file_path)
                    timestamp_str = basename.split('_', 1)[1].replace('.txt', '')
                    file_timestamp = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S')
                    
                    if file_timestamp < cutoff:
                        os.remove(file_path)
                        deleted_count += 1
                except Exception as e:
                    print(f"[{now}] Error processing file {file_path} for cleanup: {e}")
        
        if deleted_count > 0:
            print(f"[{now}] Cleaned up {deleted_count} old files (>24h)")
    
    def parse_and_persist(self, message_text, log_timestamp):
        """
        Parse Kafka message and persist if it meets criteria
        
        Args:
            message_text: Raw Kafka message text
            log_timestamp: Timestamp when message was received
        """
        # Try to parse as recommendation
        rec_match = self.recommendation_pattern.match(message_text)
        if rec_match:
            timestamp, user_id, algo, status, result, duration, unit = rec_match.groups()
            if status == '200':
                # Parse movie list from result
                movie_ids = [r.strip() for r in result.split(',') if r.strip()]
                
                # Update tracking
                user_id_int = int(user_id)
                self.update_recommendation_tracking(user_id_int, movie_ids)
                
                # Always persist recommendations
                self.ensure_output_files()
                self.current_recommendation_file.write(f"[{log_timestamp}] {message_text}\n")
                self.current_recommendation_file.flush()
                return
        
        # Try to parse as movie watch
        movie_match = self.movie_pattern.match(message_text)
        if movie_match:
            timestamp, user_id, movie_id, frame = movie_match.groups()
            user_id_int = int(user_id)
            
            if self.should_persist_event('watch', user_id_int, movie_id):
                self.ensure_output_files()
                self.current_watch_file.write(f"[{log_timestamp}] {message_text}\n")
                self.current_watch_file.flush()
            return
        
        # Try to parse as rating
        rating_match = self.rating_pattern.match(message_text)
        if rating_match:
            timestamp, user_id, movie_id, rating = rating_match.groups()
            user_id_int = int(user_id)
            
            if self.should_persist_event('rating', user_id_int, movie_id):
                self.ensure_output_files()
                self.current_rating_file.write(f"[{log_timestamp}] {message_text}\n")
                self.current_rating_file.flush()
            return
    
    def run(self):
        """Start consuming and persisting Kafka messages"""
        print(f"[{datetime.now()}] Starting persistent Kafka monitor")
        print(f"[{datetime.now()}] Server: {self.kafka_server}")
        print(f"[{datetime.now()}] Topic: {self.topic}")
        print(f"[{datetime.now()}] Output directory: {self.output_dir}")
        print(f"[{datetime.now()}] Recommendation window: {self.recommendation_window}")
        print("-" * 80)
        
        consumer = KafkaConsumer(
            self.topic,
            bootstrap_servers=self.kafka_server,
            auto_offset_reset='latest',
            enable_auto_commit=True,
            group_id='persistent_monitoring_group',
            value_deserializer=lambda x: x
        )
        
        print(f"[{datetime.now()}] Connected to Kafka. Monitoring and persisting events...\n")
        
        try:
            for message in consumer:
                try:
                    text = message.value.decode('utf-8')
                    log_timestamp = datetime.now().isoformat()
                    
                    # Parse and persist if criteria met
                    self.parse_and_persist(text, log_timestamp)
                    
                except Exception as e:
                    print(f"[{datetime.now()}] ERROR processing message: {e}")
        
        finally:
            # Clean up
            if self.current_recommendation_file:
                self.current_recommendation_file.close()
            if self.current_watch_file:
                self.current_watch_file.close()
            if self.current_rating_file:
                self.current_rating_file.close()
            print(f"\n[{datetime.now()}] Closed all output files")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Kafka stream monitor with selective persistence to hourly log files'
    )
    parser.add_argument('--server', default='fall2025-comp585.cs.mcgill.ca:9092', 
                        help='Kafka server address (default: fall2025-comp585.cs.mcgill.ca:9092)')
    parser.add_argument('--topic', default='movielog7', 
                        help='Kafka topic to subscribe to (default: movielog7)')
    parser.add_argument('--output-dir', default='./monitoring_logs',
                        help='Directory for output log files (default: ./monitoring_logs)')
    parser.add_argument('--window', type=int, default=1000,
                        help='Number of recent recommendations to track (default: 1000)')
    
    args = parser.parse_args()
    
    monitor = PersistentKafkaMonitor(
        kafka_server=args.server,
        topic=args.topic,
        output_dir=args.output_dir,
        recommendation_window=args.window
    )
    monitor.run()

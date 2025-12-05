"""
Automated Data Pipeline for Real-time Training Data Updates

This module monitors the Kafka stream in real-time and automatically:
1. Extracts unique movies and users from watch/rating patterns
2. Fetches movie and user data from the API
3. Merges the dataframes
4. Appends new entries to the training dataset
5. Uploads the dataset to S3

Can run in parallel with kafka_monitor.py
"""

import re
import os
import time
import threading
import argparse
import requests
import pandas as pd
import numpy as np
from datetime import datetime
from collections import defaultdict
from kafka import KafkaConsumer
from typing import Set, Dict, List, Optional

# Import cloud service for S3 upload
from cloud_service import CloudService


class AutomatedDataPipeline:
    def __init__(
        self,
        kafka_server: str = 'fall2025-comp585.cs.mcgill.ca:9092',
        topic: str = 'movielog7',
        data_dir: Optional[str] = None,
        batch_interval: int = 3600,  # Process batch every hour
        upload_to_s3: bool = True,  # Upload to S3 after processing
        max_size: Optional[int] = None,  # Maximum number of rows in dataset (None = no limit)
    ):
        self.kafka_server = kafka_server
        self.topic = topic
        self.s3_upload_enabled = upload_to_s3  # Renamed to avoid conflict with upload_to_s3() method
        self.max_size = max_size
        
        # Validate max_size if provided
        if self.max_size is not None:
            if not isinstance(self.max_size, (int, float)):
                print(f"[{datetime.now()}] WARNING: max_size should be a number, got {type(self.max_size)}: {self.max_size}")
                try:
                    self.max_size = int(self.max_size)
                except (ValueError, TypeError):
                    print(f"[{datetime.now()}] ERROR: Could not convert max_size to int, setting to None")
                    self.max_size = None
            elif self.max_size <= 0:
                print(f"[{datetime.now()}] WARNING: max_size must be positive, got {self.max_size}, setting to None")
                self.max_size = None
            else:
                self.max_size = int(self.max_size)  # Ensure it's an int
                print(f"[{datetime.now()}] Initialized with max_size={self.max_size} (type: {type(self.max_size)})")
        
        # Default to model/data directory (one level up from data_services)
        if data_dir is None:
            # Get script directory (data_services)
            script_dir = os.path.dirname(os.path.abspath(__file__))
            # Go up one level to milestone2, then to model/data
            milestone2_dir = os.path.dirname(script_dir)
            self.data_dir = os.path.join(milestone2_dir, 'model', '.data')
        else:
            self.data_dir = os.path.expanduser(data_dir)
        self.batch_interval = batch_interval
        
        # Ensure data directory exists
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Initialize cloud service if S3 upload is enabled
        if self.s3_upload_enabled:
            try:
                self.cloud_service = CloudService()
                print(f"[{datetime.now()}] Cloud service initialized for S3 upload")
            except Exception as e:
                print(f"[{datetime.now()}] Warning: Could not initialize cloud service: {e}")
                print(f"[{datetime.now()}] Continuing without S3 upload")
                self.s3_upload_enabled = False
                self.cloud_service = None
        else:
            self.cloud_service = None
        
        # Regex patterns for Kafka stream (matching kafka_monitor.py)
        self.movie_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?),(\d+),GET /data/m/(.+?)/(\d+)\.mpg"
        )
        self.rating_pattern = re.compile(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?),(\d+),GET /rate/(.+?)=(\d+)"
        )
        
        
        # Accumulate events in memory
        self.event_data = defaultdict(lambda: {'frames': set(), 'rating': None, 'timestamp': None})
        self.unique_movies: Set[str] = set()
        self.unique_users: Set[int] = set()
        
        # Lock for thread-safe operations
        self.lock = threading.Lock()
        
        # Track last batch processing time
        self.last_batch_time = time.time()
        
        # API base URL
        self.api_base = 'http://fall2025-comp585.cs.mcgill.ca:8080'
    
    @staticmethod
    def ensure_list(val):
        """Convert value to list format (from data_cleanup.py)"""
        if isinstance(val, list):
            return val
        elif isinstance(val, np.ndarray):
            return val.tolist()
        elif pd.isna(val):
            return []
        elif isinstance(val, str):
            # Handle string representations of lists like "[1, 2, 3]"
            val = val.strip()
            if val.startswith('[') and val.endswith(']'):
                try:
                    import json
                    return json.loads(val)
                except:
                    # If JSON fails, try eval (less safe but handles some edge cases)
                    try:
                        import ast
                        return ast.literal_eval(val)
                    except:
                        return []
            return [val] if val else []
        else:
            return [val]
    
    def flatten_json(self, y, prefix=""):
        """Flatten nested JSON structure (from data_fetching.py)"""
        out = {}
        for key, value in y.items():
            new_key = f"{key}" if prefix == "" else f"{prefix}_{key}"
            if isinstance(value, dict):
                out.update(self.flatten_json(value, new_key))
            elif isinstance(value, list):
                # Handle lists of dictionaries by grouping values by key
                if value and isinstance(value[0], dict):
                    # Get all unique keys from all dictionaries in the list
                    all_keys = set()
                    for item in value:
                        if isinstance(item, dict):
                            all_keys.update(item.keys())
                    
                    # For each key, create a list of all values for that key
                    for dict_key in all_keys:
                        key_values = []
                        for item in value:
                            if isinstance(item, dict) and dict_key in item:
                                key_values.append(item[dict_key])
                        # Store the list directly - pandas will handle it properly
                        out[f"{new_key}_{dict_key}"] = key_values if key_values else []
                else:
                    # For simple lists, store the list directly
                    out[new_key] = value if value else []
            else:
                out[new_key] = value
        return out
    
    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and process the merged data (adapted from data_cleanup.py).
        Works on DataFrames directly for batch processing.
        
        Args:
            df: DataFrame to clean
            
        Returns:
            Cleaned DataFrame
        """
        if df.empty:
            return df
        
        print(f"[{datetime.now()}] Cleaning batch data: {df.shape[0]} rows")
        raw_df = df.copy()
        
        # Fix status - fill missing with 'Released'
        if 'status' in raw_df.columns:
            raw_df.loc[raw_df['status'].isna(), 'status'] = 'Released'
        
        # Critical columns that must NEVER be dropped, regardless of missing values
        # These are essential columns from the dataset schema
        critical_columns = [
            'user_id', 'age', 'movie_id', 'minutes_wrating', 'timestamp_id', 'tmdb_id',
            'title', 'original_tit', 'adult', 'budget', 'genres_id', 'homepage',
            'overview', 'popularity', 'poster_pat', 'productior', 'release_da',
            'revenue', 'runtime', 'spoken_lai', 'vote_avera', 'vote_coun', 'profit',
            'rating', 'minutes_watched', 'timestamp',  # Additional critical columns
            # Handle variations/partial names that might appear
            'original_title', 'poster_path', 'release_date', 'spoken_languages',
            'vote_average', 'vote_count', 'production_companies', 'production_countries'
        ]
        
        # Drop fully empty columns (100% null) EXCEPT critical columns
        # This preserves schema for important columns while cleaning up truly unused ones
        for col in raw_df.columns:
            if col not in critical_columns and raw_df[col].isna().all():
                print(f"[{datetime.now()}] Dropping fully empty column: {col}")
                raw_df.drop(columns=[col], inplace=True)
        
        # Drop redundant columns (only these specific redundant name columns, not based on missing values)
        redundant_cols = ['imdb_id', 'production_countries_name', 'genres_name', 
                          'production_companies_name', 'spoken_languages_name']
        existing_redundant = [col for col in redundant_cols if col in raw_df.columns]
        if existing_redundant:
            raw_df.drop(columns=existing_redundant, inplace=True)
        
        # Replace 'null' strings with actual NaN values
        if 'release_date' in raw_df.columns:
            raw_df['release_date'] = raw_df['release_date'].replace('null', np.nan)
        
        # Convert to datetime
        if 'release_date' in raw_df.columns:
            raw_df['release_date'] = pd.to_datetime(raw_df['release_date'], errors='coerce')
        if 'timestamp' in raw_df.columns:
            raw_df['timestamp'] = pd.to_datetime(raw_df['timestamp'], errors='coerce')
        
        # Fill missing genres_id with mode
        if 'genres_id' in raw_df.columns:
            genres_id = raw_df['genres_id'].explode().dropna()
            if len(genres_id) > 0:
                genre_cnt = genres_id.value_counts()
                genre_mode = genre_cnt.idxmax()
                raw_df['genres_id'] = raw_df['genres_id'].fillna(genre_mode)
        
        # Fill missing production_companies_id with mode
        if 'production_companies_id' in raw_df.columns:
            prod_id = raw_df['production_companies_id'].explode().dropna()
            if len(prod_id) > 0:
                prod_cnt = prod_id.value_counts()
                prod_mode = prod_cnt.idxmax()
                raw_df['production_companies_id'] = raw_df['production_companies_id'].fillna(prod_mode)
        
        # Fill missing production_countries_iso_3166_1 with mode
        if 'production_countries_iso_3166_1' in raw_df.columns:
            prod_id = raw_df['production_countries_iso_3166_1'].explode().dropna()
            if len(prod_id) > 0:
                prod_cnt = prod_id.value_counts()
                prod_mode = prod_cnt.idxmax()
                raw_df['production_countries_iso_3166_1'] = raw_df['production_countries_iso_3166_1'].fillna(prod_mode)
        
        # Fill missing spoken_languages_iso_639_1 with mode
        if 'spoken_languages_iso_639_1' in raw_df.columns:
            lang_id = raw_df['spoken_languages_iso_639_1'].explode().dropna()
            if len(lang_id) > 0:
                lang_cnt = lang_id.value_counts()
                lang_mode = lang_cnt.idxmax()
                raw_df['spoken_languages_iso_639_1'] = raw_df['spoken_languages_iso_639_1'].fillna(lang_mode)
        
        # Fill empty strings for overview and poster_path
        if 'overview' in raw_df.columns:
            raw_df['overview'] = raw_df['overview'].fillna('')
        if 'poster_path' in raw_df.columns:
            raw_df['poster_path'] = raw_df['poster_path'].fillna('')
        
        # Fix data types - convert numeric columns
        int_columns = ['vote_average', 'vote_count', 'popularity', 'revenue', 'budget', 'rating']
        for col in int_columns:
            if col in raw_df.columns:
                raw_df[col] = pd.to_numeric(raw_df[col], errors='coerce')
        
        # Convert adult to boolean
        if 'adult' in raw_df.columns:
            raw_df['adult'] = raw_df['adult'].astype(bool)
        
        # Ensure list columns are properly formatted
        list_columns = ['genres_id', 'spoken_languages_iso_639_1', 
                        'production_countries_iso_3166_1', 'production_companies_id']
        for col in list_columns:
            if col in raw_df.columns:
                raw_df[col] = raw_df[col].apply(self.ensure_list)
        
        # Add profit column
        if 'revenue' in raw_df.columns and 'budget' in raw_df.columns:
            raw_df['profit'] = raw_df['revenue'] - raw_df['budget']
        
        # Note: One-hot encoding is done after merging with existing dataset
        # to ensure column consistency
        
        print(f"[{datetime.now()}] Cleaned batch data: {raw_df.shape[0]} rows, {raw_df.shape[1]} columns")
        return raw_df
    
    def apply_onehot_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply one-hot encoding to categorical features on the combined dataset.
        Handles the case where existing data may already have one-hot encoded columns.
        
        Args:
            df: Combined dataframe (old + new data)
            
        Returns:
            DataFrame with one-hot encoded categorical features
        """
        if df.empty:
            return df
        
        categorical_features = ['gender', 'occupation', 'original_language', 'status']
        existing_categorical = [col for col in categorical_features if col in df.columns]
        
        if not existing_categorical:
            print(f"[{datetime.now()}] No categorical features to encode")
            return df
        
        print(f"[{datetime.now()}] Applying one-hot encoding to: {existing_categorical}")
        
        # Check if any one-hot encoded columns already exist (from previous encoding)
        onehot_prefixes = {col: f"{col}_" for col in existing_categorical}
        existing_onehot_cols = [col for col in df.columns 
                               if any(col.startswith(prefix) for prefix in onehot_prefixes.values())]
        
        if existing_onehot_cols:
            print(f"[{datetime.now()}] Found existing one-hot encoded columns, ensuring consistency...")
            # Remove existing one-hot encoded columns before re-encoding
            df_to_encode = df.drop(columns=existing_onehot_cols)
        else:
            df_to_encode = df.copy()
        
        # Ensure timestamp is datetime before encoding (pd.get_dummies doesn't handle it well)
        if 'timestamp' in df_to_encode.columns:
            try:
                df_to_encode['timestamp'] = pd.to_datetime(df_to_encode['timestamp'], errors='coerce')
            except Exception as e:
                print(f"[{datetime.now()}] Warning: Error converting timestamp: {e}", flush=True)
        
        # Apply one-hot encoding (only to categorical columns, leaving numeric/datetime alone)
        try:
            df_encoded = pd.get_dummies(df_to_encode, columns=existing_categorical, prefix=existing_categorical)
        except Exception as e:
            print(f"[{datetime.now()}] ERROR in pd.get_dummies: {e}", flush=True)
            print(f"[{datetime.now()}] DataFrame dtypes: {df_to_encode.dtypes.to_dict()}", flush=True)
            raise
        
        # If we had existing one-hot columns, we need to ensure all columns match
        if existing_onehot_cols:
            # Get all possible one-hot columns from both old and new
            all_onehot_cols = set(df_encoded.columns) | set(existing_onehot_cols)
            
            # Add missing columns to the encoded dataframe (fill with 0)
            for col in all_onehot_cols:
                if col not in df_encoded.columns:
                    df_encoded[col] = 0
            
            # Ensure column order matches (non-onehot cols first, then onehot cols)
            non_onehot_cols = [col for col in df_encoded.columns 
                              if not any(col.startswith(prefix) for prefix in onehot_prefixes.values())]
            onehot_cols = sorted([col for col in df_encoded.columns 
                                 if any(col.startswith(prefix) for prefix in onehot_prefixes.values())])
            df_encoded = df_encoded[non_onehot_cols + onehot_cols]
        
        print(f"[{datetime.now()}] One-hot encoding complete: {df_encoded.shape[1]} columns")
        return df_encoded
    
    def parse_kafka_message(self, message) -> Optional[Dict]:
        """Parse a Kafka message and extract event data"""
        try:
            text = message.value.decode('utf-8')
            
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
            
            # Log some unmatched messages for debugging                
        except Exception as e:
            print(f"[{datetime.now()}] Error parsing message: {e}", flush=True)
        
        return None
    
    def process_event(self, event: Dict):
        """Process a parsed Kafka event and accumulate data"""
        if not event:
            return
        
        event_type = event['type']
        user_id = event['user_id']
        movie_id = event['movie_id']
        timestamp = event['timestamp']
        
        with self.lock:
            key = (user_id, movie_id)
            
            if event_type == 'watch':
                frame = event['frame']
                self.event_data[key]['frames'].add(frame)
                if self.event_data[key]['timestamp'] is None or timestamp > self.event_data[key]['timestamp']:
                    self.event_data[key]['timestamp'] = timestamp
                self.unique_movies.add(movie_id)
                self.unique_users.add(user_id)
                
            elif event_type == 'rating':
                self.event_data[key]['rating'] = event['rating']
                if self.event_data[key]['timestamp'] is None or timestamp > self.event_data[key]['timestamp']:
                    self.event_data[key]['timestamp'] = timestamp
                self.unique_movies.add(movie_id)
                self.unique_users.add(user_id)
    
    def build_event_dataframe(self) -> pd.DataFrame:
        """Convert accumulated events to a DataFrame matching kafka_stream format
        NOTE: This method should be called while already holding self.lock"""
        if not self.event_data:
            return pd.DataFrame()
        
        rows = []
        for (user_id, movie_id), value in self.event_data.items():
            # Calculate minutes watched from unique frames count
            unique_frames = len(value['frames'])
            rows.append({
                'user_id': user_id,
                'movie_id': movie_id,
                'minutes_watched': unique_frames,
                'rating': value['rating'] if value['rating'] is not None else None,
                'timestamp': value['timestamp']
            })
        
        df = pd.DataFrame(rows)
        return df
    
    def fetch_movie_data_df(self, movie_list: List[str]) -> pd.DataFrame:
        """Fetch movie data from API, update existing file, and return as DataFrame"""
        if not movie_list:
            return pd.DataFrame()
        
        # Check existing movie data to avoid re-fetching
        movie_data_path = os.path.join(self.data_dir, 'movie_data.parquet')
        existing_movies = set()
        existing_df = pd.DataFrame()
        if os.path.exists(movie_data_path):
            try:
                existing_df = pd.read_parquet(movie_data_path)
                if 'id' in existing_df.columns:
                    existing_movies = set(existing_df['id'].astype(str))
            except Exception as e:
                print(f"[{datetime.now()}] Warning: Could not read existing movie data: {e}")
        
        # Filter out movies we already have
        new_movies = [m for m in movie_list if m not in existing_movies]
        
        if not new_movies:
            print(f"[{datetime.now()}] All {len(movie_list)} movies already in dataset")
            return existing_df
        
        print(f"[{datetime.now()}] Fetching {len(new_movies)} new movies (skipping {len(movie_list) - len(new_movies)} existing)")
        
        all_movie_data = []
        consecutive_errors = 0
        max_consecutive_errors = 10
        
        for i, movie_id in enumerate(new_movies):
            url = f"{self.api_base}/movie/{movie_id}"
            try:
                r = requests.get(url, timeout=10)
                if r.status_code == 200:
                    raw_data = r.json()
                    movie_data = self.flatten_json(raw_data)
                    all_movie_data.append(movie_data)
                    consecutive_errors = 0
                    
                    if (i + 1) % 100 == 0:
                        print(f"[{datetime.now()}] Fetched {i + 1}/{len(new_movies)} movies")
                else:
                    print(f"[{datetime.now()}] Error fetching movie {movie_id}: Status {r.status_code}")
                    consecutive_errors += 1
                    
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, 
                    requests.exceptions.RequestException) as e:
                print(f"[{datetime.now()}] Network error for movie {movie_id}: {e}")
                consecutive_errors += 1
                
                if consecutive_errors >= max_consecutive_errors:
                    print(f"[{datetime.now()}] Too many consecutive errors, waiting 30 seconds...")
                    time.sleep(30)
                    consecutive_errors = 0
                    continue
            
            # Small delay to avoid overwhelming the server
            if (i + 1) % 100 == 0:
                time.sleep(0.1)
        
        if all_movie_data:
            # Combine with existing data and save
            new_df = pd.DataFrame(all_movie_data)
            if not existing_df.empty:
                combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                combined_df = combined_df.drop_duplicates(subset=['id'], keep='last')
            else:
                combined_df = new_df
            
            # Save updated movie data
            combined_df.to_parquet(movie_data_path, index=False)
            print(f"[{datetime.now()}] Updated movie_data.parquet with {len(new_df)} new movies")
            return combined_df
        
        return existing_df
    
    def fetch_user_data_df(self, user_list: List[int]) -> pd.DataFrame:
        """Fetch user data from API, update existing file, and return as DataFrame"""
        if not user_list:
            return pd.DataFrame()
        
        # Check existing user data to avoid re-fetching
        user_data_path = os.path.join(self.data_dir, 'user_data.csv')
        existing_users = set()
        existing_df = pd.DataFrame()
        if os.path.exists(user_data_path):
            try:
                existing_df = pd.read_csv(user_data_path)
                if 'user_id' in existing_df.columns:
                    existing_users = set(existing_df['user_id'].astype(int))
            except Exception as e:
                print(f"[{datetime.now()}] Warning: Could not read existing user data: {e}")
        
        # Filter out users we already have
        new_users = [u for u in user_list if u not in existing_users]
        
        if not new_users:
            print(f"[{datetime.now()}] All {len(user_list)} users already in dataset")
            return existing_df
        
        print(f"[{datetime.now()}] Fetching {len(new_users)} new users (skipping {len(user_list) - len(new_users)} existing)")
        
        all_user_data = []
        consecutive_errors = 0
        max_consecutive_errors = 10
        
        for i, user_id in enumerate(new_users):
            url = f"{self.api_base}/user/{user_id}"
            try:
                r = requests.get(url, timeout=10)
                if r.status_code == 200:
                    user_data = r.json()
                    all_user_data.append(user_data)
                    consecutive_errors = 0
                    
                    if (i + 1) % 10000 == 0:
                        print(f"[{datetime.now()}] Fetched {i + 1}/{len(new_users)} users")
                else:
                    print(f"[{datetime.now()}] Error fetching user {user_id}: Status {r.status_code}")
                    consecutive_errors += 1
                    
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                    requests.exceptions.RequestException) as e:
                print(f"[{datetime.now()}] Network error for user {user_id}: {e}")
                consecutive_errors += 1
                
                if consecutive_errors >= max_consecutive_errors:
                    print(f"[{datetime.now()}] Too many consecutive errors, waiting 30 seconds...")
                    time.sleep(30)
                    consecutive_errors = 0
                    continue
            
            # Small delay to avoid overwhelming the server
            if (i + 1) % 100 == 0:
                time.sleep(0.1)
        
        if all_user_data:
            # Combine with existing data and save
            new_df = pd.DataFrame(all_user_data)
            if not existing_df.empty:
                combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                combined_df = combined_df.drop_duplicates(subset=['user_id'], keep='last')
            else:
                combined_df = new_df
            
            # Save updated user data
            combined_df.to_csv(user_data_path, index=False)
            print(f"[{datetime.now()}] Updated user_data.csv with {len(new_df)} new users")
            return combined_df
        
        return existing_df
    
    def merge_datasets(self, event_df: pd.DataFrame, movie_df: pd.DataFrame, 
                      user_df: pd.DataFrame) -> pd.DataFrame:
        """Merge event, movie, and user dataframes (matching merge_datasets logic)"""
        if event_df.empty:
            return pd.DataFrame()
        
        if movie_df.empty:
            print(f"[{datetime.now()}] Warning: No movie data available")
            return pd.DataFrame()
        
        if user_df.empty:
            print(f"[{datetime.now()}] Warning: No user data available")
            return pd.DataFrame()
        
        # Merge: event -> movie -> user (matching data_fetching.py logic)
        merged_data = pd.merge(event_df, movie_df, left_on='movie_id', right_on='id', how='inner')
        merged_data = pd.merge(user_df, merged_data, on='user_id', how='inner')
        
        return merged_data
    
    def detect_and_merge_followups(self, existing_data: pd.DataFrame, new_data: pd.DataFrame) -> pd.DataFrame:
        """
        Detect and merge follow-up events (same user watching same movie across batch boundaries).
        
        A follow-up is detected when:
        1. Same (user_id, movie_id) exists in both datasets
        2. Timestamps are within batch_interval of each other
        3. Combined watch time <= movie runtime (to ensure it's the same viewing session)
        
        Returns merged dataframe with follow-ups combined.
        """
        if existing_data.empty or new_data.empty:
            return pd.concat([existing_data, new_data], ignore_index=True)
        
        # Ensure timestamp columns have matching dtypes (convert both to datetime if present)
        if 'timestamp' in existing_data.columns:
            existing_data['timestamp'] = pd.to_datetime(existing_data['timestamp'], errors='coerce')
        if 'timestamp' in new_data.columns:
            new_data['timestamp'] = pd.to_datetime(new_data['timestamp'], errors='coerce')
        
        # Ensure required columns exist
        required_cols = ['user_id', 'movie_id', 'minutes_watched']
        if not all(col in existing_data.columns for col in required_cols):
            return pd.concat([existing_data, new_data], ignore_index=True)
        if not all(col in new_data.columns for col in required_cols):
            return pd.concat([existing_data, new_data], ignore_index=True)
        
        # Check if runtime column exists (from movie metadata)
        has_runtime = 'runtime' in existing_data.columns and 'runtime' in new_data.columns
        has_timestamp = 'timestamp' in existing_data.columns and 'timestamp' in new_data.columns
        
        # Find potential follow-ups: same (user_id, movie_id) pairs
        existing_keys = set(zip(existing_data['user_id'], existing_data['movie_id']))
        new_keys = set(zip(new_data['user_id'], new_data['movie_id']))
        potential_followups = existing_keys.intersection(new_keys)
        
        if not potential_followups:
            # No overlap, just concatenate
            return pd.concat([existing_data, new_data], ignore_index=True)
        
        print(f"[{datetime.now()}] Found {len(potential_followups)} potential follow-up events to check")
        
        # Process each potential follow-up
        merged_rows = []
        followups_merged = 0
        
        # Get rows from existing data that might be follow-ups
        existing_followup_mask = existing_data.apply(
            lambda row: (row['user_id'], row['movie_id']) in potential_followups, axis=1
        )
        existing_followups = existing_data[existing_followup_mask].copy()
        existing_non_followups = existing_data[~existing_followup_mask].copy()
        
        # Get rows from new data that might be follow-ups
        new_followup_mask = new_data.apply(
            lambda row: (row['user_id'], row['movie_id']) in potential_followups, axis=1
        )
        new_followups = new_data[new_followup_mask].copy()
        new_non_followups = new_data[~new_followup_mask].copy()
        
        # Track which rows to exclude from existing and new data (by index)
        existing_to_remove = set()
        new_to_remove = set()
        
        # Process each potential follow-up pair
        for user_id, movie_id in potential_followups:
            existing_rows = existing_followups[
                (existing_followups['user_id'] == user_id) & 
                (existing_followups['movie_id'] == movie_id)
            ]
            new_rows = new_followups[
                (new_followups['user_id'] == user_id) & 
                (new_followups['movie_id'] == movie_id)
            ]
            
            if existing_rows.empty or new_rows.empty:
                continue
            
            # Take the most recent existing row and most recent new row
            if has_timestamp:
                existing_row = existing_rows.sort_values('timestamp').iloc[-1]
                new_row = new_rows.sort_values('timestamp').iloc[-1]
            else:
                existing_row = existing_rows.iloc[-1]
                new_row = new_rows.iloc[-1]
            
            # Check timestamp proximity (within batch_interval)
            is_followup = True
            if has_timestamp:
                try:
                    existing_ts = pd.to_datetime(existing_row['timestamp'])
                    new_ts = pd.to_datetime(new_row['timestamp'])
                    time_diff = (new_ts - existing_ts).total_seconds()
                    if time_diff > self.batch_interval or time_diff < 0:
                        is_followup = False
                except Exception:
                    is_followup = False
            
            # Check if combined watch time <= movie runtime
            if is_followup and has_runtime:
                try:
                    existing_watch = float(existing_row['minutes_watched']) if pd.notna(existing_row['minutes_watched']) else 0
                    new_watch = float(new_row['minutes_watched']) if pd.notna(new_row['minutes_watched']) else 0
                    combined_watch = existing_watch + new_watch
                    runtime = float(new_row['runtime']) if pd.notna(new_row['runtime']) else None
                    
                    if runtime is not None and combined_watch > runtime:
                        is_followup = False
                except Exception:
                    pass  # If we can't check, assume it's a follow-up
            
            if is_followup:
                # Merge: combine watch times, take latest rating and timestamp
                merged_row = new_row.copy()
                existing_watch = float(existing_row['minutes_watched']) if pd.notna(existing_row['minutes_watched']) else 0
                new_watch = float(new_row['minutes_watched']) if pd.notna(new_row['minutes_watched']) else 0
                merged_row['minutes_watched'] = existing_watch + new_watch
                
                # Take rating from new row if available, otherwise keep existing
                if pd.isna(merged_row.get('rating')) and pd.notna(existing_row.get('rating')):
                    merged_row['rating'] = existing_row['rating']
                
                merged_rows.append(merged_row)
                followups_merged += 1
                
                # Mark these rows for removal (use original index from source dataframes)
                existing_to_remove.add(existing_row.name)
                new_to_remove.add(new_row.name)
        
        # Remove merged rows from existing and new data
        existing_remaining = existing_data[~existing_data.index.isin(existing_to_remove)]
        new_remaining = new_data[~new_data.index.isin(new_to_remove)]
        
        # Combine all data: non-followups + merged follow-ups
        if merged_rows:
            merged_df = pd.DataFrame(merged_rows)
            combined_data = pd.concat([existing_remaining, new_remaining, merged_df], ignore_index=True)
        else:
            combined_data = pd.concat([existing_remaining, new_remaining], ignore_index=True)
        
        if followups_merged > 0:
            print(f"[{datetime.now()}] Merged {followups_merged} follow-up events")
        
        return combined_data
    
    def upload_to_s3(self, local_file_path: str, remote_file_path: str):
        """Upload file to S3 using cloud service"""
        if not self.upload_to_s3 or self.cloud_service is None:
            return
        
        try:
            self.cloud_service.upload_file(local_file_path, remote_file_path)
            print(f"[{datetime.now()}] Successfully uploaded {local_file_path} to S3: {remote_file_path}")
        except Exception as e:
            print(f"[{datetime.now()}] Error uploading to S3: {e}")
    
    def trim_dataset_to_max_size(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Trim dataset to max_size ONLY when it exceeds the limit.
        This method should only be called when len(df) > max_size.
        
        Heuristic:
        1. First, remove old entries where minutes_watched < 50% of movie runtime
        2. Then, remove old entries with empty/null rating column
        3. Finally, remove oldest entries until there's space for new entries
        
        NOTE: Critical columns ('rating', 'runtime') are NEVER removed - only rows with null values in these columns may be removed during trimming.
        
        Args:
            df: Combined dataset (existing + new)
            
        Returns:
            Trimmed DataFrame
        """
        # Double-check: only trim if we exceed max_size
        # Add explicit type checking and validation
        if self.max_size is None:
            print(f"[{datetime.now()}] max_size is None, skipping trim")
            return df
        
        if not isinstance(self.max_size, (int, float)) or self.max_size <= 0:
            print(f"[{datetime.now()}] WARNING: Invalid max_size value: {self.max_size} (type: {type(self.max_size)}), skipping trim")
            return df
        
        if len(df) <= self.max_size:
            print(f"[{datetime.now()}] Dataset size ({len(df)}) does not exceed max_size ({self.max_size}), skipping trim")
            return df
        
        print(f"[{datetime.now()}] Dataset size ({len(df)}) exceeds max_size ({self.max_size}), trimming...")
        
        # Calculate how many rows we need to remove to get to max_size
        rows_to_remove = len(df) - self.max_size
        rows_to_remove = max(0, rows_to_remove)  # Ensure non-negative
        
        if rows_to_remove <= 0:
            return df
        
        # Sort by timestamp (oldest first) if available, otherwise keep original order
        if 'timestamp' in df.columns:
            df_sorted = df.sort_values('timestamp', na_position='first')
        else:
            df_sorted = df.copy()
        
        df_trimmed = df_sorted.copy()
        rows_removed = 0
        
        # Step 1: Remove old entries where minutes_watched < 50% of movie runtime
        if rows_to_remove > 0 and 'minutes_watched' in df_trimmed.columns and 'runtime' in df_trimmed.columns:
            # Calculate watch percentage for each entry
            def calculate_watch_percentage(row):
                try:
                    minutes_watched = float(row['minutes_watched']) if pd.notna(row['minutes_watched']) else 0
                    runtime = float(row['runtime']) if pd.notna(row['runtime']) else None
                    if runtime is not None and runtime > 0:
                        return minutes_watched / runtime
                    return None
                except (ValueError, TypeError):
                    return None
            
            watch_percentages = df_trimmed.apply(calculate_watch_percentage, axis=1)
            low_watch_mask = (watch_percentages < 0.5) & (watch_percentages.notna())
            low_watch_entries = df_trimmed[low_watch_mask]
            
            if len(low_watch_entries) > 0:
                # Remove oldest entries with low watch percentage (up to rows_to_remove)
                entries_to_remove = min(rows_to_remove, len(low_watch_entries))
                low_watch_to_remove = low_watch_entries.head(entries_to_remove)
                
                # Remove these entries
                df_trimmed = df_trimmed.drop(low_watch_to_remove.index)
                rows_removed += entries_to_remove
                rows_to_remove -= entries_to_remove
                
                print(f"[{datetime.now()}] Removed {entries_to_remove} old entries with watch time < 50% of runtime")
        
        # Step 2: Remove old entries with empty/null rating column
        if rows_to_remove > 0 and 'rating' in df_trimmed.columns:
            # Find entries with null/empty ratings
            null_rating_mask = df_trimmed['rating'].isna() | (df_trimmed['rating'] == '')
            null_rating_entries = df_trimmed[null_rating_mask]
            
            if len(null_rating_entries) > 0:
                # Remove oldest entries with null ratings (up to rows_to_remove)
                entries_to_remove = min(rows_to_remove, len(null_rating_entries))
                null_rating_to_remove = null_rating_entries.head(entries_to_remove)
                
                # Remove these entries
                df_trimmed = df_trimmed.drop(null_rating_to_remove.index)
                rows_removed += entries_to_remove
                rows_to_remove -= entries_to_remove
                
                print(f"[{datetime.now()}] Removed {entries_to_remove} old entries with null ratings")
        
        # Step 3: If still not enough, remove oldest entries
        if rows_to_remove > 0 and len(df_trimmed) > self.max_size:
            # Calculate how many more we need to remove to reach max_size
            additional_to_remove = len(df_trimmed) - self.max_size
            additional_to_remove = max(0, additional_to_remove)
            
            if additional_to_remove > 0:
                # Remove oldest entries
                if 'timestamp' in df_trimmed.columns:
                    # Sort by timestamp to ensure we remove oldest
                    df_trimmed = df_trimmed.sort_values('timestamp', na_position='first')
                    oldest_entries = df_trimmed.head(additional_to_remove)
                else:
                    # No timestamp, remove from the beginning (assuming original order)
                    oldest_entries = df_trimmed.head(additional_to_remove)
                
                df_trimmed = df_trimmed.drop(oldest_entries.index)
                rows_removed += additional_to_remove
                print(f"[{datetime.now()}] Removed {additional_to_remove} additional oldest entries")
        
        print(f"[{datetime.now()}] Trimmed dataset: {len(df)} -> {len(df_trimmed)} rows (removed {rows_removed} total)")
        return df_trimmed
    
    def append_to_training_dataset(self, new_data: pd.DataFrame):
        """
        Load training dataset, detect and merge follow-ups, apply one-hot encoding,
        append new entries, save, and upload to S3.
        """
        if new_data.empty:
            print(f"[{datetime.now()}] No new data to append")
            return
        
        # Use merged dataset in data directory root (not Train subdirectory)
        clean_parquet_path = os.path.join(self.data_dir, 'clean_data.parquet')
        clean_csv_path = os.path.join(self.data_dir, 'clean_data.csv')
        
        # Load existing training data (prefer clean_data.parquet, fallback to Train/clean_data.parquet for backward compatibility)
        existing_data = None
        if os.path.exists(clean_parquet_path):
            try:
                existing_data = pd.read_parquet(clean_parquet_path)
                print(f"[{datetime.now()}] Loaded existing training data from clean_data.parquet: {len(existing_data)} rows")
            except Exception as e:
                print(f"[{datetime.now()}] Error loading clean_data.parquet: {e}")
        else:
            # Fallback to Train directory for backward compatibility
            train_dir = os.path.join(self.data_dir, 'Train')
            train_clean_path = os.path.join(train_dir, 'clean_data.parquet')
            train_merged_path = os.path.join(train_dir, 'merged_data.parquet')
            
            if os.path.exists(train_clean_path):
                try:
                    existing_data = pd.read_parquet(train_clean_path)
                    print(f"[{datetime.now()}] Loaded existing training data from Train/clean_data.parquet: {len(existing_data)} rows")
                except Exception as e:
                    print(f"[{datetime.now()}] Error loading Train/clean_data.parquet: {e}")
            elif os.path.exists(train_merged_path):
                try:
                    existing_data = pd.read_parquet(train_merged_path)
                    print(f"[{datetime.now()}] Loaded existing training data from Train/merged_data.parquet: {len(existing_data)} rows")
                except Exception as e:
                    print(f"[{datetime.now()}] Error loading Train/merged_data.parquet: {e}")
        
        if existing_data is not None:
            try:
                # Detect and merge follow-ups before appending
                combined_data = self.detect_and_merge_followups(existing_data, new_data)
                
                # Remove any remaining duplicates (keep latest based on timestamp if available)
                if 'timestamp' in combined_data.columns:
                    combined_data = combined_data.sort_values(['user_id', 'movie_id', 'timestamp'])
                    combined_data = combined_data.drop_duplicates(
                        subset=['user_id', 'movie_id'], 
                        keep='last'
                    )
                else:
                    combined_data = combined_data.drop_duplicates(
                        subset=['user_id', 'movie_id'], 
                        keep='last'
                    )
                
                print(f"[{datetime.now()}] Combined dataset: {len(combined_data)} rows (added {len(combined_data) - len(existing_data)} net new rows)")
                
            except Exception as e:
                print(f"[{datetime.now()}] Error processing existing training data: {e}")
                combined_data = new_data
        else:
            print(f"[{datetime.now()}] No existing training data, creating new dataset")
            combined_data = new_data
        
        # Apply one-hot encoding to the combined dataset to ensure consistency
        combined_data = self.apply_onehot_encoding(combined_data)
        
        # Trim dataset to max_size ONLY if it exceeds the limit
        # We want to grow to max_size first, then trim when we exceed it
        print(f"[{datetime.now()}] Checking trim condition: dataset_size={len(combined_data)}, max_size={self.max_size}, type(max_size)={type(self.max_size)}")
        
        if self.max_size is not None:
            # Validate max_size is a positive number
            if not isinstance(self.max_size, (int, float)) or self.max_size <= 0:
                print(f"[{datetime.now()}] WARNING: Invalid max_size value: {self.max_size} (type: {type(self.max_size)}), skipping trim")
            elif len(combined_data) > self.max_size:
                print(f"[{datetime.now()}] Dataset size ({len(combined_data)}) exceeds max_size ({self.max_size}), trimming...")
                combined_data = self.trim_dataset_to_max_size(combined_data)
            else:
                print(f"[{datetime.now()}] Dataset size ({len(combined_data)}) is below max_size ({self.max_size}), no trimming needed")
        else:
            print(f"[{datetime.now()}] max_size is None, no size limit - dataset size: {len(combined_data)}")
        
        # Ensure list columns are consistently lists before saving to parquet
        list_columns = ['genres_id', 'production_companies_id', 'production_countries_iso_3166_1', 
                       'spoken_languages_iso_639_1', 'keywords_id']
        for col in list_columns:
            if col in combined_data.columns:
                try:
                    combined_data[col] = combined_data[col].apply(self.ensure_list)
                except Exception as e:
                    print(f"[{datetime.now()}] Warning: Could not ensure list format for {col}: {e}", flush=True)
        
        # Ensure datetime columns are properly formatted for parquet
        datetime_columns = ['release_date', 'timestamp']
        for col in datetime_columns:
            if col in combined_data.columns:
                try:
                    # Convert to datetime, then to string to avoid parquet datetime issues
                    combined_data[col] = pd.to_datetime(combined_data[col], errors='coerce')
                    # Convert to ISO format string for parquet compatibility
                    combined_data[col] = combined_data[col].astype(str)
                except Exception as e:
                    print(f"[{datetime.now()}] Warning: Could not convert datetime for {col}: {e}", flush=True)
        
        # Handle completely empty columns (100% null) - ensure they have a proper dtype for parquet
        # Empty columns with object dtype can cause issues when saving to parquet
        for col in combined_data.columns:
            if combined_data[col].isna().all():  # Column is completely empty
                # Check current dtype
                current_dtype = combined_data[col].dtype
                # If it's object dtype (which pandas uses for all-null columns by default), 
                # convert to a more specific nullable dtype
                if current_dtype == 'object':
                    # Try to infer a better dtype based on column name or use float64 as default
                    if 'id' in col.lower() or col.endswith('_id'):
                        # Likely an ID column, use nullable int64
                        combined_data[col] = combined_data[col].astype('Int64')  # Nullable integer
                    elif 'date' in col.lower() or 'time' in col.lower():
                        # Likely a date/time column, keep as object (will be handled by datetime conversion above if needed)
                        pass
                    else:
                        # Default to nullable float64 for numeric columns, or keep object for strings
                        # Check if column name suggests it's numeric
                        numeric_keywords = ['count', 'average', 'rating', 'score', 'budget', 'revenue', 'profit', 'popularity']
                        if any(keyword in col.lower() for keyword in numeric_keywords):
                            combined_data[col] = combined_data[col].astype('Float64')  # Nullable float
                        # Otherwise keep as object (string) - parquet can handle nullable object columns
        
        # Save updated training dataset as both parquet and CSV in data directory root
        try:
            combined_data.to_parquet(clean_parquet_path, index=False)
            print(f"[{datetime.now()}] Successfully saved parquet file", flush=True)
        except Exception as e:
            print(f"[{datetime.now()}] ERROR saving parquet: {e}", flush=True)
            # Try to identify problematic columns
            for col in combined_data.columns:
                try:
                    test_df = combined_data[[col]]
                    test_df.to_parquet('/tmp/test.parquet', index=False)
                except Exception as col_err:
                    print(f"[{datetime.now()}] Column {col} has issue: {col_err}", flush=True)
            raise
        
        # Save CSV file (independent of parquet - will save even if parquet fails above)
        try:
            combined_data.to_csv(clean_csv_path, index=False)
            print(f"[{datetime.now()}] Successfully saved CSV file", flush=True)
        except Exception as e:
            print(f"[{datetime.now()}] ERROR saving CSV: {e}", flush=True)
            # Don't raise - CSV is optional, continue with uploads
        
        print(f"[{datetime.now()}] Saved training dataset to:")
        print(f"  - {clean_parquet_path}")
        print(f"  - {clean_csv_path}")
        
        # Upload to S3
        if self.s3_upload_enabled:
            # Upload clean_data files to S3 (in data root, not Train subdirectory)
            s3_parquet_path = "data/clean_data.parquet"
            s3_csv_path = "data/clean_data.csv"
            self.upload_to_s3(clean_parquet_path, s3_parquet_path)
            self.upload_to_s3(clean_csv_path, s3_csv_path)
    
    def process_batch(self):
        """Process accumulated events: fetch data, merge, and append to training dataset"""
        try:
            with self.lock:
                # Extract unique movies and users
                movies = list(self.unique_movies)
                users = list(self.unique_users)
                event_count = len(self.event_data)
                
                if event_count == 0:
                    return
                
                # Build event dataframe
                event_df = self.build_event_dataframe()
                
                if event_df.empty:
                    return
                
                print(f"[{datetime.now()}] Processing batch: {len(event_df)} events, {len(movies)} movies, {len(users)} users", flush=True)
            
            # Fetch data from API (outside lock to avoid blocking)
            # Note: fetch methods already skip movies/users that exist in dataset
            movie_df = self.fetch_movie_data_df(movies)
            user_df = self.fetch_user_data_df(users)
        except Exception as e:
            print(f"[{datetime.now()}] ERROR in process_batch (early): {e}", flush=True)
            import traceback
            traceback.print_exc()
            return
        
        # Merge datasets
        merged_df = self.merge_datasets(event_df, movie_df, user_df)
        
        if not merged_df.empty:
            # Clean the merged data before appending
            cleaned_df = self.clean_dataframe(merged_df)
            
            # Append to training dataset
            self.append_to_training_dataset(cleaned_df)
            
            # Clear accumulated data after successful processing
            with self.lock:
                self.event_data.clear()
                self.unique_movies.clear()
                self.unique_users.clear()
                print(f"[{datetime.now()}] Cleared accumulated data after successful batch processing")
        else:
            print(f"[{datetime.now()}] No merged data to append (merge failed or empty)")
    
    def run(self):
        """Start monitoring Kafka stream and processing batches"""
        import sys
        sys.stdout.flush()  # Ensure output is flushed immediately
        
        print(f"[{datetime.now()}] Starting automated data pipeline", flush=True)
        print(f"  Kafka server: {self.kafka_server}", flush=True)
        print(f"  Topic: {self.topic}", flush=True)
        print(f"  Data directory: {self.data_dir}", flush=True)
        print(f"  Batch interval: {self.batch_interval} seconds", flush=True)
        print(f"  S3 upload: {'enabled' if self.s3_upload_enabled else 'disabled'}", flush=True)
        print(f"  Max dataset size: {self.max_size if self.max_size else 'unlimited'}", flush=True)
        
        # Check and log current training dataset size
        clean_parquet_path = os.path.join(self.data_dir, 'clean_data.parquet')
        dataset_size = 0
        if os.path.exists(clean_parquet_path):
            try:
                existing_data = pd.read_parquet(clean_parquet_path)
                dataset_size = len(existing_data)
                print(f"[{datetime.now()}] Current training dataset size: {dataset_size:,} rows (from {clean_parquet_path})", flush=True)
            except Exception as e:
                print(f"[{datetime.now()}] Warning: Could not read clean_data.parquet to check size: {e}", flush=True)
        else:
            print(f"[{datetime.now()}] No existing training dataset found - will create new one", flush=True)
        
        try:
            # Consume Kafka messages (same pattern as kafka_monitor.py for service use)
            print(f"[{datetime.now()}] Connecting to Kafka...", flush=True)
            # Start batch processing thread (like kafka_monitor.py)
            def batch_processing_loop():
                """Background thread that processes batches at regular intervals"""
                while True:
                    time.sleep(self.batch_interval)
                    try:
                        with self.lock:
                            event_count = len(self.event_data)
                        
                        if event_count > 0:
                            print(f"[{datetime.now()}] Batch interval reached, processing {event_count} events...", flush=True)
                            self.process_batch()
                        else:
                            print(f"[{datetime.now()}] Batch interval reached, but no events to process", flush=True)
                    except Exception as e:
                        print(f"[{datetime.now()}] Error in batch processing: {e}", flush=True)
                        import traceback
                        traceback.print_exc()
            
            batch_thread = threading.Thread(target=batch_processing_loop, daemon=True)
            batch_thread.start()
            print(f"[{datetime.now()}] Started batch processing thread (interval: {self.batch_interval}s)", flush=True)
            
            consumer = KafkaConsumer(
                self.topic,
                bootstrap_servers=self.kafka_server,
                auto_offset_reset='latest',  # Start from latest messages
                enable_auto_commit=True,
                group_id='data_pipeline_group_v2',  # New group to start fresh
                value_deserializer=lambda x: x
            )
            
            print(f"[{datetime.now()}] Connected to Kafka. Monitoring stream...", flush=True)
        except Exception as e:
            print(f"[{datetime.now()}] ERROR: Failed to connect to Kafka: {e}", flush=True)
            raise
        
        message_count = 0
        matched_count = 0
        last_stats_time = time.time()
        
        print(f"[{datetime.now()}] Waiting for messages from Kafka...", flush=True)
        
        # Main loop - just process messages 
        for message in consumer:
            current_time = time.time()
            message_count += 1
            
            # Debug: show first few messages
            if message_count <= 5:
                text = message.value.decode('utf-8')[:150]
                print(f"[{datetime.now()}] Message #{message_count}: {text}", flush=True)
            
            event = self.parse_kafka_message(message)
            if event:
                matched_count += 1
                self.process_event(event)
            
            # Show progress every 1000 messages
            if message_count % 1000000 == 0:
                print(f"[{datetime.now()}] Processed {message_count} messages ({matched_count} matched)", flush=True)
            
            # Show stats every 30 seconds
            if current_time - last_stats_time >= 30:
                with self.lock:
                    event_count = len(self.event_data)
                    movie_count = len(self.unique_movies)
                    user_count = len(self.unique_users)
                print(f"[{datetime.now()}] Stats: {event_count} events accumulated, {movie_count} unique movies, {user_count} unique users", flush=True)
                last_stats_time = current_time


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Automated data pipeline for real-time training data updates')
    parser.add_argument('--kafka-server', default='fall2025-comp585.cs.mcgill.ca:9092', 
                       help='Kafka server address')
    parser.add_argument('--topic', default='movielog7', help='Kafka topic name')
    parser.add_argument('--data-dir', default=None, help='Data directory path (default: model/.data)')
    parser.add_argument('--batch-interval', type=int, default=3600, 
                       help='Batch processing interval in seconds (default: 3600 = 1 hour)')
    parser.add_argument('--no-s3-upload', action='store_true', 
                       help='Disable S3 upload after processing')
    parser.add_argument('--max-size', type=int, default=2000000, required=False,
                       help='Maximum number of rows in dataset (default: None = no limit)')
    
    args = parser.parse_args()
    
    pipeline = AutomatedDataPipeline(
        kafka_server=args.kafka_server,
        topic=args.topic,
        data_dir=args.data_dir,
        batch_interval=args.batch_interval,
        upload_to_s3=not args.no_s3_upload,
        max_size=args.max_size
    )
    
    try:
        pipeline.run()
    except KeyboardInterrupt:
        print(f"\n[{datetime.now()}] Shutting down...")
        # Process any remaining data before exit
        pipeline.process_batch()


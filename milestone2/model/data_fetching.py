"Script to fetch data from the API and Kafka stream"

import requests
import re
import csv
import os
import pandas as pd
from confluent_kafka import Consumer, TopicPartition
import datetime
import argparse
from pydantic import BaseModel
from typing import Optional
from cloud_storage import (
    upload_to_training_data,
    upload_to_test_data,
    upload_to_root_data,
)


class Settings(BaseModel):
    start_date: Optional[datetime.datetime] = None
    end_date: datetime.datetime
    split: str
    file_extension: str
    save_to_drive: bool


def flatten_json(y, prefix=""):
    out = {}
    for key, value in y.items():
        new_key = f"{key}" if prefix == "" else f"{prefix}_{key}"
        if isinstance(value, dict):
            out.update(flatten_json(value, new_key))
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


def fetch_kafka_stream(settings: Settings):

    if settings.split == "train":
        file_name = "user_event.txt"
    else:
        file_name = f"user_event_{settings.file_extension}.txt"
    file_path = os.path.expanduser(
        f"./milestone2/model/data/{settings.split}/{file_name}"
    )

    # Kafka config
    conf = {
        "bootstrap.servers": "fall2025-comp585.cs.mcgill.ca:9092",
        "group.id": "payload-filter-group-"
        + str(datetime.datetime.now().timestamp()),  # unique group ID
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    }
    consumer = Consumer(conf)
    consumer.subscribe(["movielog7"])

    # Use start_date and end_date from settings
    start_date = settings.start_date
    end_date = settings.end_date

    # If start_date is provided, seek to that timestamp
    if start_date is not None:
        print(f"Seeking to start date: {start_date.strftime('%Y-%m-%d')}")
        # Poll once to get partition assignment
        consumer.poll(timeout=10)
        # Get assigned partitions
        partitions = consumer.assignment()
        if partitions:
            # Convert start_date to milliseconds timestamp
            timestamp_ms = int(start_date.timestamp() * 1000)
            # Create TopicPartition objects with timestamps
            timestamped_partitions = [
                TopicPartition(tp.topic, tp.partition, timestamp_ms)
                for tp in partitions
            ]
            # Get offsets for the timestamp
            offsets = consumer.offsets_for_times(timestamped_partitions)
            # Seek to those offsets
            for tp in offsets:
                if tp.offset >= 0:  # -1 means no message at that timestamp
                    consumer.seek(tp)
                    print(f"Seeked partition {tp.partition} to offset {tp.offset}")
                else:
                    print(
                        f" No messages found at timestamp for partition {tp.partition}"
                    )
        else:
            print(" No partitions assigned yet, will start from beginning")
    print(f" Listening for messages from Kafka topic 'movielog7'...")
    if start_date is not None:
        print(
            f" DateRange: [{start_date.strftime('%Y-%m-%d')}, {end_date.strftime('%Y-%m-%d')})"
        )
    else:
        print(f" Date Range: [beginning, {end_date.strftime('%Y-%m-%d')})")

    message_count = 0
    skipped_count = 0
    with open(file_path, "w", encoding="utf-8") as f:
        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            try:
                line = msg.value().decode("utf-8")
                timestamp_str = line.split(",")[0]
                ts = datetime.datetime.fromisoformat(timestamp_str)

                # Check if message is before start_date (skip it)
                if start_date is not None and ts < start_date:
                    skipped_count += 1
                    if skipped_count % 1000 == 0:
                        print(f"Skipped {skipped_count} messages before start date...")
                    continue

                # Check if message is at or after end_date (stop, exclusive)
                if ts >= end_date:
                    print(f"Reached end date: {ts} >= {end_date}")
                    break
                f.write(line + "\n")
                message_count += 1
            except Exception as e:
                print(f"Skipping malformed line: {e}")

    consumer.close()
    if skipped_count > 0:
        print(f"Skipped {skipped_count} messages before start date")
    print(f"Stream saved to {file_path} with {message_count} messages.")
    if settings.save_to_drive:
        if settings.split == "train":
            upload_to_training_data(file_path, file_name)
        else:
            upload_to_test_data(file_path, file_name)


def fetch_user_data(settings: Settings):
    nUsers = 1000000
    file_path = os.path.expanduser("./milestone2/model/data/user_data.csv")

    start_id = 1
    mode = "w"

    if os.path.exists(file_path):
        try:
            # Use pandas to read the existing file and find the last user_id
            df = pd.read_csv(file_path)
            if not df.empty:
                last_user_id = df["user_id"].max()
                start_id = last_user_id + 1
                mode = "a"
                print(
                    f"Resuming from user ID {start_id} (found {len(df)} existing users)"
                )
            else:
                print("File exists but is empty, starting from beginning")
        except Exception as e:
            print(f"Error reading existing file: {e}, starting from beginning")
            start_id = 1
            mode = "w"

    if start_id <= nUsers:
        with open(file_path, mode) as f:
            writer = None
            consecutive_errors = 0
            max_consecutive_errors = 10

            for i in range(start_id, nUsers + 1):
                url = f"http://fall2025-comp585.cs.mcgill.ca:8080/user/{i}"

                try:
                    r = requests.get(url, timeout=10)
                    if r.status_code == 200:
                        # We go off the knowledge the API provides no missing headers for users and all the data is already flat
                        # Otherwise the runtime is way too long
                        user_data = r.json()
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=user_data.keys())
                            if mode == "w":  # Only write header for new files
                                writer.writeheader()
                        writer.writerow(user_data)
                        consecutive_errors = 0

                        if i % 10000 == 0:
                            print(f"Processed {i} users")

                    else:
                        print(
                            f"Error fetching user data for user {i}: Status {r.status_code}"
                        )
                        consecutive_errors += 1

                except (
                    requests.exceptions.ConnectionError,
                    requests.exceptions.Timeout,
                    requests.exceptions.RequestException,
                ) as e:
                    print(f"Network error for user {i}: {e}")
                    consecutive_errors += 1

                    if consecutive_errors >= max_consecutive_errors:
                        print(
                            f"Too many consecutive errors ({consecutive_errors}), waiting 30 seconds before retrying..."
                        )
                        import time

                        time.sleep(30)
                        consecutive_errors = 0
                        continue

                # Small delay to avoid overwhelming the server
                if i % 100 == 0:
                    time.sleep(0.1)

        print(f"Completed fetching user data to {file_path}")
        if settings.save_to_drive:
            upload_to_root_data(file_path, "user_data.csv")
    else:
        print(f"User data file is already complete (up to user {nUsers})")


"""
We fetched the Kafka stream in a txt file from which we extract patterns to put into a csv file
"""


def kafka_stream(settings: Settings):
    if settings.split == "train":
        event_file = os.path.expanduser("./milestone2/model/data/user_event.txt")
        output_file_name = "event_data.csv"
    else:
        event_file = os.path.expanduser(
            f"./milestone2/model/data/user_event_{settings.file_extension}.txt"
        )
        output_file_name = f"event_data_{settings.file_extension}.csv"
    output_file = os.path.expanduser(
        f"./milestone2/model/data/{settings.split}/{output_file_name}"
    )

    movie_pattern = re.compile(
        r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})((?::\d{2})?),(\d+),GET /data/m/(.+)/(\d+)\.mpg"
    )
    rating_pattern = re.compile(
        r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})((?::\d{2})?),(\d+),GET /rate/(.+)=(\d+)"
    )

    event_data = {}
    movie_list = []
    with open(event_file, "r") as f:
        for line in f:
            movie_match = movie_pattern.match(line)
            rating_match = rating_pattern.match(line)
            if movie_match:
                timestamp, _, user_id, movie_id, frame = movie_match.groups()
                key = (user_id, movie_id)
                event_data.setdefault(
                    key, {"frames": set(), "rating": None, "timestamp": timestamp}
                )
                event_data[key]["frames"].add(int(frame))
                if movie_list.count(movie_id) == 0:
                    movie_list.append(movie_id)
            elif rating_match:
                timestamp, _, user_id, movie_id, rating = rating_match.groups()
                # print(f"found rating for {movie_id}")
                key = (user_id, movie_id)
                event_data.setdefault(
                    key, {"frames": set(), "rating": None, "timestamp": timestamp}
                )
                event_data[key]["rating"] = int(rating)

    if not os.path.exists(output_file):
        with open(output_file, "w") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["user_id", "movie_id", "minutes_watched", "rating", "timestamp"]
            )
            for key, value in event_data.items():
                # Calculate minutes watched from unique frames count
                unique_frames = len(value["frames"])
                writer.writerow(
                    [
                        key[0],
                        key[1],
                        unique_frames,
                        value["rating"] if value["rating"] is not None else "",
                        value["timestamp"],
                    ]
                )

    print(f"Done parsing kafka stream to {output_file}")
    if settings.save_to_drive:
        if settings.split == "train":
            upload_to_training_data(output_file, output_file_name)
        else:
            upload_to_test_data(output_file, output_file_name)
    return movie_list


""" We look at the watched movies from the event stream and fetch the movie data from the API"""


def fetch_movie_data(movie_list: list, settings: Settings):
    file_path = os.path.expanduser("./milestone2/model/data/movie_data.parquet")
    if os.path.exists(file_path):
        movie_data_df = pd.read_parquet(file_path)
        # Use pandas vectorized operation to filter out existing movies
        print("Original movie list has length: ", len(movie_list))
        movie_series = pd.Series(movie_list)
        mask = ~movie_series.isin(movie_data_df["id"])
        movie_list = movie_series[mask].tolist()
        num_existing = (~mask).sum()
        print(f"Found {num_existing} movies already in dataset, skipping them")
    else:
        movie_data_df = pd.DataFrame()
    print(f"Fetching movie data for {len(movie_list)} new movies")
    all_movie_data = []

    for movie_id in movie_list:
        url = f"http://fall2025-comp585.cs.mcgill.ca:8080/movie/{movie_id}"
        r = requests.get(url)
        if r.status_code == 200:
            raw_data = r.json()
            movie_data = flatten_json(raw_data)
            all_movie_data.append(movie_data)
        else:
            print(f"Error fetching movie data for movie {movie_id}")
            continue

    # Only update and save if we fetched new movies
    if all_movie_data:
        movie_data_df_new = pd.DataFrame(all_movie_data)
        movie_data_df = pd.concat([movie_data_df, movie_data_df_new], ignore_index=True)
        # Save as Parquet to preserve list data types
        movie_data_df.to_parquet(file_path, index=False)
        print(
            f"Done fetching movie data to {file_path}, added {len(all_movie_data)} new movies"
        )
        if settings.save_to_drive:
            upload_to_root_data(file_path, "movie_data.parquet")
    else:
        print(f"No new movies to fetch, movie data file unchanged")


def merge_datasets(settings: Settings):
    # Merge datasets into one so every instance of user_id watching a movie with its metadata
    # Note: Only users with at least one watch/rating event will be included in the merged dataset
    # Users with no interactions are automatically excluded (this is expected for CF training)
    user_data = pd.read_csv(os.path.expanduser("./milestone2/model/data/user_data.csv"))
    movie_data = pd.read_parquet(
        os.path.expanduser("./milestone2/model/data/movie_data.parquet")
    )
    if settings.split == "train":
        event_data = pd.read_csv(
            os.path.expanduser("./milestone2/model/data/event_data.csv")
        )
    else:
        event_data = pd.read_csv(
            os.path.expanduser(
                f"./milestone2/model/data/event_data_{settings.file_extension}.csv"
            )
        )
    print("User data: ", user_data.head())
    print("Movie data: ", movie_data.head())
    print("Event data: ", event_data.head())
    merged_data = pd.merge(event_data, movie_data, left_on="movie_id", right_on="id")
    merged_data = pd.merge(user_data, merged_data, on="user_id")
    # Save merged data as Parquet to preserve list data types
    if settings.split == "train":
        file_name = "merged_data.parquet"
    else:
        file_name = f"merged_data_{settings.file_extension}.parquet"
    file_path = os.path.expanduser(
        f"./milestone2/model/data/{settings.split}/{file_name}"
    )
    merged_data.to_parquet(file_path, index=False)
    print(f"Done merging datasets to {file_path}")
    if settings.save_to_drive:
        if settings.split == "train":
            upload_to_training_data(file_path, file_name)
        else:
            upload_to_test_data(file_path, file_name)


def treat_args(args):
    preprocessed_args = {}
    if args.end_date is None:
        preprocessed_args["end_date"] = datetime.datetime.now()
    else:
        # Convert to datetime at start of day
        preprocessed_args["end_date"] = datetime.datetime.fromisoformat(
            args.end_date + "T00:00:00"
        )
    if args.start_date is None:
        preprocessed_args["start_date"] = None
    else:
        # Convert to datetime at start of day
        preprocessed_args["start_date"] = datetime.datetime.fromisoformat(
            args.start_date + "T00:00:00"
        )

    preprocessed_args["file_extension"] = (
        f"{args.split}_{datetime.date.today().strftime("%Y-%m-%d")}"
    )
    preprocessed_args["split"] = args.split
    preprocessed_args["save_to_drive"] = args.save_to_drive
    settings = Settings(**preprocessed_args)
    return settings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--split",
        type=str,
        required=False,
        default="train",
        choices=["train", "test"],
        help="Split to train or test",
    )
    ap.add_argument(
        "--start_date",
        type=str,
        required=False,
        default=None,
        help="Start date to split the data in YYYY-MM-DD format",
    )
    ap.add_argument(
        "--end_date",
        type=str,
        required=False,
        default=None,
        help="End date to split the data in YYYY-MM-DD format",
    )
    ap.add_argument(
        "--save_to_drive",
        action="store_true",
        required=False,
        default=False,
        help="Save the data to the drive",
    )
    args = ap.parse_args()
    settings = treat_args(args)

    fetch_user_data()
    # Fetch Kafka stream then based off movies added, fetch movie data
    movie_list = kafka_stream(settings)
    fetch_movie_data(movie_list, settings)
    merge_datasets(settings)


if __name__ == "__main__":
    main()

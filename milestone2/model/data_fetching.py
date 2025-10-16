"Script to fetch data from the API and Kafka stream"

import requests
import re
import csv
import os
import pandas as pd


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


def fetch_user_data():
    nUsers = 1000000
    file_path = os.path.expanduser("./milestone1/model/data/user_data.csv")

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
    else:
        print(f"User data file is already complete (up to user {nUsers})")


"""
We fetched the Kafka stream in a txt file from which we extract patterns to put into a csv file
"""


def kafka_stream():
    event_file = os.path.expanduser("./milestone1/model/data/user_event.txt")
    output_file = os.path.expanduser("./milestone1/model/data/event_data.csv")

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
    return movie_list


""" We look at the watched movies from the event stream and fetch the movie data from the API"""


def fetch_movie_data(movie_list: list):
    file_path = os.path.expanduser("./milestone1/model/data/movie_data.parquet")
    print(f"Fetching movie data for {len(movie_list)} movies")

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

    movie_data_df = pd.DataFrame(all_movie_data)
    # Save as Parquet to preserve list data types
    movie_data_df.to_parquet(file_path, index=False)

    print(f"Done fetching movie data to {file_path}")


def merge_datasets():
    # Merge datasets into one so every instance of user_id watching a movie with its metadata
    user_data = pd.read_csv(os.path.expanduser("./milestone1/model/data/user_data.csv"))
    movie_data = pd.read_parquet(
        os.path.expanduser("./milestone1/model/data/movie_data.parquet")
    )
    event_data = pd.read_csv(
        os.path.expanduser("./milestone1/model/data/event_data.csv")
    )
    print("User data: ", user_data.head())
    print("Movie data: ", movie_data.head())
    print("Event data: ", event_data.head())
    merged_data = pd.merge(event_data, movie_data, left_on="movie_id", right_on="id")
    merged_data = pd.merge(user_data, merged_data, on="user_id")
    # Save merged data as Parquet to preserve list data types
    merged_data.to_parquet(
        os.path.expanduser("./milestone1/model/data/merged_data.parquet"), index=False
    )
    print(
        f"Done merging datasets to {os.path.expanduser('./milestone1/model/data/merged_data.parquet')}"
    )


def main():
    fetch_user_data()
    # Fetch Kafka stream then based off movies added, fetc movie data
    movie_list = kafka_stream()
    fetch_movie_data(movie_list)
    merge_datasets()


if __name__ == "__main__":
    main()

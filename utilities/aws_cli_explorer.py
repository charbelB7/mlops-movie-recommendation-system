import os
import sys
import boto3
import argparse


def get_s3_client():
    """Initializes the S3 client using environment variables."""
    # Check if variables exist
    required_vars = ['AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_REGION', 'AWS_S3_BUCKET_NAME']
    missing = [var for var in required_vars if var not in os.environ]

    if missing:
        print(f"Error: Missing environment variables: {', '.join(missing)}")
        sys.exit(1)

    return boto3.client(
        's3',
        aws_access_key_id=os.environ['AWS_ACCESS_KEY_ID'],
        aws_secret_access_key=os.environ['AWS_SECRET_ACCESS_KEY'],
        region_name=os.environ['AWS_REGION']
    )


def build_tree_structure(contents):
    """Converts a flat list of S3 keys into a nested dictionary."""
    tree = {}
    for obj in contents:
        key = obj['Key']
        # Skip trailing slashes (empty folders) if desired, or handle them
        if key.endswith('/'): continue

        parts = key.split('/')
        current_level = tree

        for part in parts:
            if part not in current_level:
                current_level[part] = {}
            current_level = current_level[part]
    return tree


def print_tree(node, prefix=""):
    """Recursively prints the dictionary as an ASCII tree."""
    keys = sorted(list(node.keys()))
    total = len(keys)

    for index, key in enumerate(keys):
        is_last = (index == total - 1)
        connector = "└── " if is_last else "├── "

        print(f"{prefix}{connector}{key}")

        # Prepare prefix for children
        child_prefix = prefix + ("    " if is_last else "│   ")

        # If the node is a dictionary and has children (it's a folder)
        if isinstance(node[key], dict) and node[key]:
            print_tree(node[key], child_prefix)


def handle_tree():
    """Handles the 'tree' command."""
    s3 = get_s3_client()
    bucket = os.environ['AWS_S3_BUCKET_NAME']

    # Paginator handles buckets with >1000 objects
    paginator = s3.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=bucket)

    all_objects = []
    for page in pages:
        if 'Contents' in page:
            all_objects.extend(page['Contents'])

    if not all_objects:
        print(f"Bucket '{bucket}' is empty.")
        return

    print(f". (root: {bucket})")
    file_tree = build_tree_structure(all_objects)
    print_tree(file_tree)


def handle_cat(path: str):
    """Handles the 'cat' command."""
    s3 = get_s3_client()
    bucket = os.environ['AWS_S3_BUCKET_NAME']

    try:
        response = s3.get_object(Bucket=bucket, Key=path)
        # Reading the stream
        content = response['Body'].read()

        # Attempt to decode as utf-8 text, otherwise print error or raw bytes
        try:
            print(content.decode('utf-8'))
        except UnicodeDecodeError:
            print("Error: File is binary or not UTF-8 encoded. Cannot print to console.")

    except s3.exceptions.NoSuchKey:
        print(f"Error: The file '{path}' does not exist in bucket '{bucket}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="S3 CLI Tool")
    subparsers = parser.add_subparsers(dest='command', required=True, help='Action to perform')

    # Tree command
    subparsers.add_parser('tree', help='Show all files in bucket as a tree')

    # Cat command
    cat_parser = subparsers.add_parser('cat', help='Print content of a specific file')
    cat_parser.add_argument('path', type=str, help='Full file path (key) from bucket root')

    args = parser.parse_args()

    if args.command == 'tree':
        handle_tree()
    elif args.command == 'cat':
        handle_cat(args.path)
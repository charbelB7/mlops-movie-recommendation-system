import json
import argparse
import sys
from pathlib import Path

# Map container names to metadata files
METADATA_FILE_NAME = {
    'movie_recommendation_a': 'model_a_metadata.json',
    'movie_recommendation_b': 'model_b_metadata.json',
}


def read_metadata(model_name, field=None):
    """
    Read metadata from the JSON file for a given model.
    
    Args:
        model_name: Name of the container (e.g., 'movie_recommendation_a', 'movie_recommendation_b')
        field: Optional specific field to retrieve from the metadata
        
    Returns:
        The metadata value or entire metadata dict
    """
    metadata_file = METADATA_FILE_NAME.get(model_name.lower())
    if not metadata_file:
        print(f"Unknown container name: {model_name}", file=sys.stderr)
        sys.exit(1)
    
    # Construct path to metadata file
    script_dir = Path(__file__).parent.parent
    metadata_path = script_dir / 'service' / '.artifacts' / metadata_file
    
    if not metadata_path.exists():
        print(f"Metadata file not found: {metadata_path}", file=sys.stderr)
        sys.exit(1)
    
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON from {metadata_path}: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error reading {metadata_path}: {e}", file=sys.stderr)
        sys.exit(1)
    
    if field:
        if field not in metadata:
            print(f"Field '{field}' not found in metadata", file=sys.stderr)
            sys.exit(1)
        return metadata[field]
    
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description='Read metadata from model JSON files'
    )
    
    parser.add_argument('--metadata', required=True, help='Model name to read metadata from')
    parser.add_argument('--metadata-field', help='Specific field to read from metadata')
    
    args = parser.parse_args()
    
    result = read_metadata(args.metadata, args.metadata_field)
    print(result)


if __name__ == '__main__':
    main()

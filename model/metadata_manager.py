import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

# Lazy initialization of S3Utils - only create when needed
_s3_instance = None

def get_s3():
    """Get or create S3Utils instance lazily, handling initialization errors."""
    global _s3_instance
    if _s3_instance is None:
        try:
            from s3_utils import S3Utils
            _s3_instance = S3Utils()
        except Exception as e:
            print(f"Warning: Could not initialize S3Utils: {e}")
            # Return None if S3 is unavailable
            return None
    return _s3_instance

def create_metadata(
    artifact_path: Path | str,
    data_path: Path | str,
    parameters: Dict[str, Any],
    version: str | None = None,
) -> Path:
    """
    Creates a metadata.json file for a given model artifact.
    
    Args:
        artifact_path: Path to the model artifact (.pkl.gz)
        data_path: Path to the data used for training
        parameters: Dictionary of model parameters
        version: Optional version string. If None, derived from artifact name.
        data_version: Optional version string for the data used for training. If None, derived from data path.
    Returns:
        Path to the created metadata file.
    """
    artifact_path = Path(artifact_path)
    if version is None:
        # Assume artifact name format: name_YYYY-MM-DD-T-HH-MM-SS.pkl.gz
        # We want to remove all extensions (e.g. .pkl.gz)
        name = artifact_path.name
        while "." in name:
            name = Path(name).stem
        version = name
    
    # Try to get data version from S3, but don't fail if S3 is unavailable
    data_version = None
    try:
        s3 = get_s3()
        if s3 is not None:
            data_version = s3.get_version("data/clean_data.parquet")
        else:
            print("Warning: S3Utils not available, skipping data version lookup")
    except Exception as e:
        print(f"Warning: Could not get data version from S3: {e}")
        print("Continuing without data version in metadata...")
    
    metadata = {
        "version": version,
        "trained_on": Path(data_path).name,
        "parameters": parameters,
        "timestamp": datetime.now().isoformat(),
        "data_version": data_version
    }
    
    metadata_path = artifact_path.parent / f"{artifact_path.stem}_metadata.json"
    
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"Metadata created at: {metadata_path}")
    return metadata_path

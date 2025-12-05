"""
Upload artifacts script that:
1. Finds the latest milestone2_dual*.pkl.gz file in model/.artifacts
2. Renames current model_b to model_a in S3
3. Uploads the new artifact as model_b
"""

from pathlib import Path
from datetime import datetime
from typing import Tuple
from cloud_service import CloudService


def find_latest_milestone2_artifact(artifacts_dir: Path) -> Tuple[Path, Path]:
    """
    Find the latest milestone2_dual*.pkl.gz file and its associated metadata.
    
    Args:
        artifacts_dir: Directory containing artifacts
        
    Returns:
        Tuple of (artifact_path, metadata_path)
    """
    artifacts_dir = Path(artifacts_dir)
    if not artifacts_dir.exists():
        raise FileNotFoundError(f"Artifacts directory not found: {artifacts_dir}")
    
    # Find all milestone2_dual*.pkl.gz files
    milestone2_files = list(artifacts_dir.glob("milestone2_dual*.pkl.gz"))
    
    if not milestone2_files:
        raise FileNotFoundError(f"No milestone2_dual*.pkl.gz files found in {artifacts_dir}")
    
    # Extract timestamps and find the latest
    # Format: milestone2_dual_{YYYY-MM-DDTHH-MM-SS}.pkl.gz
    latest_file = None
    latest_timestamp = None
    
    for pkl_file in milestone2_files:
        # Remove .pkl.gz extension to get base name
        name_without_ext = pkl_file.name.replace('.pkl.gz', '')
        
        # Split by underscore - last part should be the timestamp
        parts = name_without_ext.split('_')
        if len(parts) < 3:  # Need at least milestone2, dual, and timestamp
            # Fallback to file modification time
            file_time = datetime.fromtimestamp(pkl_file.stat().st_mtime)
            if latest_timestamp is None or file_time > latest_timestamp:
                latest_timestamp = file_time
                latest_file = pkl_file
            continue
        
        # Last part should be the timestamp (format: YYYY-MM-DDTHH-MM-SS)
        timestamp_str = parts[-1]
        
        try:
            # Parse timestamp: YYYY-MM-DDTHH-MM-SS
            timestamp = datetime.strptime(timestamp_str, "%Y-%m-%dT-%H-%M-%S")
            if latest_timestamp is None or timestamp > latest_timestamp:
                latest_timestamp = timestamp
                latest_file = pkl_file
        except ValueError:
            # If parsing fails, use file modification time as fallback
            file_time = datetime.fromtimestamp(pkl_file.stat().st_mtime)
            if latest_timestamp is None or file_time > latest_timestamp:
                latest_timestamp = file_time
                latest_file = pkl_file
    
    if latest_file is None:
        raise ValueError("Could not determine latest milestone2 artifact")
    
    # Find associated metadata file
    # Pattern from metadata_manager.py: {artifact_path.stem}_metadata.json
    # For milestone2_cf_2025-12-05T-01-43-53.pkl.gz:
    #   .stem removes .gz -> milestone2_cf_2025-12-05T-01-43-53.pkl
    #   Then add _metadata.json -> milestone2_cf_2025-12-05T-01-43-53.pkl_metadata.json
    metadata_path = latest_file.parent / f"{latest_file.stem}_metadata.json"
    
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found for {latest_file}. "
            f"Expected: {metadata_path}"
        )
    
    print(f"Found latest milestone2 artifact: {latest_file}")
    print(f"Associated metadata: {metadata_path}")
    
    return latest_file, metadata_path


def main():
    """Main function to upload artifacts."""
    # Initialize CloudService
    cloud_service = CloudService()
    
    # Get paths
    model_dir = Path(__file__).resolve().parent.parent / "model"
    artifacts_dir = model_dir / ".artifacts"
    
    # Step 1: Find latest milestone2_dual artifact
    print("=" * 68)
    print("STEP 1: Finding latest milestone2_dual artifact")
    print("=" * 68)
    artifact_path, metadata_path = find_latest_milestone2_artifact(artifacts_dir)
    
    # Step 2: Rename current model_b to model_a in S3
    print("\n" + "=" * 68)
    print("STEP 2: Renaming model_b to model_a in S3")
    print("=" * 68)
    
    model_b_pkl = "model/latest/model_b.pkl.gz"
    model_b_json = "model/latest/model_b.json"
    model_a_pkl = "model/latest/model_a.pkl.gz"
    model_a_json = "model/latest/model_a.json"
    
    # Copy model_b to model_a (this effectively renames it)
    cloud_service.copy_object(model_b_pkl, model_a_pkl)
    cloud_service.copy_object(model_b_json, model_a_json)
    
    # Note: We don't delete model_b here because we'll overwrite it in step 3
    
    # Step 3: Upload new artifact as model_b
    print("\n" + "=" * 68)
    print("STEP 3: Uploading new artifact as model_b")
    print("=" * 68)
    
    cloud_service.upload_file(str(artifact_path), model_b_pkl)
    cloud_service.upload_file(str(metadata_path), model_b_json)
    
    # Also upload to history (like in train_models.py lines 276-277)
    history_pkl = f"model/history/{artifact_path.name}"
    history_json = f"model/history/{metadata_path.name}"
    
    cloud_service.upload_file(str(artifact_path), history_pkl)
    cloud_service.upload_file(str(metadata_path), history_json)
    
    print("\n" + "=" * 68)
    print("Artifact upload completed successfully!")
    print("=" * 68)
    print(f"Uploaded artifact: {artifact_path.name}")
    print(f"Uploaded metadata: {metadata_path.name}")


if __name__ == "__main__":
    main()


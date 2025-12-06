"""
S3Utils is now a wrapper around CloudService to maintain backward compatibility.
All functionality is provided by CloudService from data_services/cloud_service.py
"""
import sys
from pathlib import Path
from typing import Any, Dict

# Add parent directory to path to import CloudService
parent_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(parent_dir))
# Also add /data_services in case it's copied separately in Docker
sys.path.insert(0, "/data_services")

from data_services.cloud_service import CloudService
from metadata_manager import create_metadata

class S3Utils(CloudService):
    """
    Backward-compatible wrapper around CloudService.
    Reuses all functionality from CloudService while maintaining the S3Utils interface.
    """
    
    def download_file(self, remote_file_path: str, local_file_path: str) -> bool:
        """
        Download file from S3. Wrapper around CloudService.download_file()
        that maintains the original return type (bool instead of raising exceptions).
        """
        try:
            # Call parent's download_file which may raise exceptions
            super().download_file(remote_file_path, local_file_path)
            return True
        except Exception as e:
            print(f"Error downloading file from S3: {e}")
            return False

    def upload_artifact(self, artifact_path: Path | str, metadata_path: Path | str, isB=False, is_history: bool = False) -> bool:
        """
        Upload artifact to S3.
        """
        super().upload_file(artifact_path, f"model/latest/{artifact_path.name}")
        super().upload_file(metadata_path, f"model/latest/{metadata_path.name}")
        return True
    



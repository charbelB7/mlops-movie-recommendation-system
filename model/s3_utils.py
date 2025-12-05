"""
S3Utils is now a wrapper around CloudService to maintain backward compatibility.
All functionality is provided by CloudService from data_services/cloud_service.py
"""
import sys
from pathlib import Path

# Add parent directory to path to import CloudService
parent_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(parent_dir))

from data_services.cloud_service import CloudService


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



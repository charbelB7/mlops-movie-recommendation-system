import boto3
from boto3.s3.transfer import S3UploadFailedError
from botocore.exceptions import ClientError

import os
from dotenv import load_dotenv
import argparse
class CloudService:
    def __init__(self):
        load_dotenv()
        self.access_key = os.getenv("AWS_ACCESS_KEY_ID")
        self.secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.region = os.getenv("AWS_REGION")
        self.bucket_name = os.getenv("AWS_S3_BUCKET_NAME")
        self.s3 = boto3.client('s3', aws_access_key_id=self.access_key, aws_secret_access_key=self.secret_key, region_name=self.region)
    

    def upload_file(self, local_file_path: str, remote_file_path: str) :
        
        if os.path.exists(local_file_path):
            try:
                response = self.s3.put_object(Bucket=self.bucket_name, Key=remote_file_path, Body=open(local_file_path, 'rb'))
                print(f"File uploaded successfully to {remote_file_path}")
                return response['VersionId']
            except ClientError as e:
                print(f"Error uploading file to S3: {e}")
                raise e
        else:
            print(f"File does not exist: {local_file_path}")
            raise FileNotFoundError(f"File does not exist: {local_file_path}")
        
    def download_file(self, remote_file_path: str, local_file_path: str, version_id: str = None) -> bool:
        os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
        try:
            if version_id:
                response = self.s3.get_object(Bucket=self.bucket_name, Key=remote_file_path, VersionId=version_id)
            else:
                response = self.s3.get_object(Bucket=self.bucket_name, Key=remote_file_path)
            with open(local_file_path, 'wb') as f:
                f.write(response['Body'].read())
            print(f"File downloaded successfully to {local_file_path}")
            return True
        except ClientError as e:
            print(f"Error downloading file from S3: {e}")
            raise e
        except Exception as e:
            print(f"Error downloading file from S3: {e}")
            raise e

    
    def sync_s3_to_local(self, local_dir: str, remote_dir: str)->bool :
        """
        Sync files from S3 bucket to local directory, preserving directory structure.
        
        Example: If remote_dir is "Data/" and S3 has "Data/Test/test.csv",
        it will be downloaded to "local_dir/Test/test.csv"
        
        To sync from bucket root, use "" or "/" as remote_dir.
        """
        try:
            # Ensure local directory exists
            os.makedirs(local_dir, exist_ok=True)
            
            # Handle root directory case: empty string or just "/"
            if not remote_dir or remote_dir == "/":
                s3_prefix = ""
                normalized_remote_dir = ""
            else:
                # Normalize remote_dir to always end with / for prefix matching
                normalized_remote_dir = remote_dir.rstrip('/') + '/'
                s3_prefix = normalized_remote_dir
            
            # List all objects in the S3 bucket under the remote_dir prefix
            paginator = self.s3.get_paginator('list_objects_v2')
            pages = paginator.paginate(Bucket=self.bucket_name, Prefix=s3_prefix)
            
            downloaded_count = 0
            for page in pages:
                if 'Contents' not in page:
                    continue
                    
                for obj in page['Contents']:
                    # Get the object key (full path in S3)
                    remote_file_path = obj['Key']
                    
                    # Skip if it's a directory marker (ends with /)
                    if remote_file_path.endswith('/'):
                        continue
                    
                    # Remove the normalized remote_dir prefix to get relative path
                    # This preserves the subdirectory structure (e.g., "Test/test.csv")
                    if normalized_remote_dir and remote_file_path.startswith(normalized_remote_dir):
                        relative_path = remote_file_path[len(normalized_remote_dir):]
                    else:
                        # For root directory or if prefix doesn't match, use the full key
                        relative_path = remote_file_path
                    
                    # Convert S3 path separators to OS-specific separators
                    relative_path = relative_path.replace('/', os.sep)
                    
                    # Construct local file path preserving directory structure
                    local_file_path = os.path.join(local_dir, relative_path)
                    
                    # Create local directory structure if needed
                    # Only create directory if there's a parent directory (not root-level files)
                    local_file_dir = os.path.dirname(local_file_path)
                    if local_file_dir:
                        os.makedirs(local_file_dir, exist_ok=True)
                    
                    # Download the file
                    try:
                        response = self.s3.get_object(Bucket=self.bucket_name, Key=remote_file_path)
                        with open(local_file_path, 'wb') as f:
                            f.write(response['Body'].read())
                        downloaded_count += 1
                        print(f"Downloaded: {remote_file_path} -> {local_file_path}")
                    except ClientError as e:
                        print(f"Error downloading {remote_file_path}: {e}")
                        continue
            
            print(f"Sync completed. Downloaded {downloaded_count} file(s) from S3 to {local_dir}")
            return True
            
        except ClientError as e:
            print(f"Error syncing from S3 to local: {e}")
            return False
        except Exception as e:
            print(f"Unexpected error during sync: {e}")
            return False

    def sync_local_to_s3(self, local_dir: str, remote_dir: str)->bool :
        """
        Sync files from local directory to S3 bucket, preserving directory structure.
        
        To sync to bucket root, use "" or "/" as remote_dir.
        """
        try:
            if not os.path.exists(local_dir):
                print(f"Local directory does not exist: {local_dir}")
                return False
            
            uploaded_count = 0
            
            # Handle root directory case: empty string or just "/"
            if not remote_dir or remote_dir == "/":
                normalized_remote_dir = ""
            else:
                # Normalize remote_dir to always end with /
                normalized_remote_dir = remote_dir.rstrip('/') + '/'
            
            # Walk through local directory recursively
            for root, dirs, files in os.walk(local_dir):
                for file in files:
                    local_file_path = os.path.join(root, file)
                    
                    # Get relative path from local_dir
                    relative_path = os.path.relpath(local_file_path, local_dir)
                    
                    # Convert to forward slashes for S3 (S3 uses / as separator)
                    relative_path = relative_path.replace('\\', '/')
                    
                    # Construct S3 key
                    if normalized_remote_dir:
                        remote_file_path = normalized_remote_dir + relative_path
                    else:
                        # For root directory, use relative path directly
                        remote_file_path = relative_path
                    
                    # Upload the file
                    try:
                        with open(local_file_path, 'rb') as f:
                            self.s3.put_object(
                                Bucket=self.bucket_name,
                                Key=remote_file_path,
                                Body=f
                            )
                        uploaded_count += 1
                        print(f"Uploaded: {local_file_path} -> {remote_file_path}")
                    except ClientError as e:
                        print(f"Error uploading {local_file_path}: {e}")
                        continue
            
            print(f"Sync completed. Uploaded {uploaded_count} file(s) from {local_dir} to S3")
            return True
            
        except ClientError as e:
            print(f"Error syncing from local to S3: {e}")
            return False
        except Exception as e:
            print(f"Unexpected error during sync: {e}")
            return False

    def copy_object(self, source_key: str, dest_key: str) -> None:
        """
        Copy an object within the same S3 bucket from source_key to dest_key.
        This is used for renaming objects in S3.
        
        Note: Requires s3:GetObject permission on source and s3:PutObject on destination.
        
        Args:
            source_key: Source object key in S3
            dest_key: Destination object key in S3
        """
        try:
            copy_source = {'Bucket': self.bucket_name, 'Key': source_key}
            self.s3.copy_object(CopySource=copy_source, Bucket=self.bucket_name, Key=dest_key)
            print(f"Copied {source_key} to {dest_key}")
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                print(f"Warning: {source_key} does not exist in S3, skipping copy")
            else:
                print(f"Error copying object in S3: {e}")
                raise e

    def get_version(self, remote_file_path: str) -> str:
        """
        Get the latest version ID for a specified file in S3.
        
        Returns the version ID string, or None if the file doesn't exist or has no versions.
        """
        try:
            # List all object versions for the specific file
            paginator = self.s3.get_paginator('list_object_versions')
            pages = paginator.paginate(Bucket=self.bucket_name, Prefix=remote_file_path)
            
            for page in pages:
                # Process versions
                if 'Versions' in page:
                    for version in page['Versions']:
                        key = version['Key']
                        
                        # Only process exact match (not prefix matches)
                        if key != remote_file_path:
                            continue
                        
                        # Return the latest version ID
                        if version.get('IsLatest', False):
                            return version.get('VersionId')
                
                # Process delete markers (if latest is a delete marker, return None)
                if 'DeleteMarkers' in page:
                    for delete_marker in page['DeleteMarkers']:
                        key = delete_marker['Key']
                        
                        # Only process exact match
                        if key != remote_file_path:
                            continue
                        
                        # If latest is a delete marker, file is deleted
                        if delete_marker.get('IsLatest', False):
                            print(f"File {remote_file_path} is deleted (latest is a delete marker)")
                            return None
            
            print(f"No versions found for {remote_file_path}")
            return None
            
        except ClientError as e:
            print(f"Error getting version from S3: {e}")
            raise e
        except Exception as e:
            print(f"Unexpected error getting version: {e}")
            raise e

def get_project_path(*path_parts):
    """
    Get an absolute path relative to the milestone2 directory.
    This allows the script to work from any directory.
    """
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Go up one level from data_services/ to milestone2/
    milestone2_dir = os.path.dirname(script_dir)
    # Join with the requested path parts
    return os.path.join(milestone2_dir, *path_parts)

def main():
    parser = argparse.ArgumentParser(description="Sync files between local directories and S3")
    parser.add_argument("--fetch", choices=["data", "artifacts", "all"], required=False, 
                       help="Fetch files from S3 to local")
    parser.add_argument("--upload", choices=["data", "artifacts", "all"], required=False, 
                       help="Upload files from local to S3")

    args = parser.parse_args()

    s3 = CloudService()
    
    # Get absolute paths relative to milestone2 directory
    model_data_dir = get_project_path("model", ".data")
    artifacts_dir = get_project_path("service", ".artifacts")
    
    if args.fetch:
        if args.fetch == "data":
            # Ensure .data directory exists before syncing
            os.makedirs(model_data_dir, exist_ok=True)
            s3.sync_s3_to_local(model_data_dir, "data")
        elif args.fetch == "artifacts":
            # Ensure .artifacts directory exists before syncing
            os.makedirs(artifacts_dir, exist_ok=True)
            s3.sync_s3_to_local(artifacts_dir, "model/latest")
        elif args.fetch == "all":
            # Ensure directories exist before syncing
            os.makedirs(model_data_dir, exist_ok=True)
            os.makedirs(artifacts_dir, exist_ok=True)
            s3.sync_s3_to_local(model_data_dir, "data")
            s3.sync_s3_to_local(artifacts_dir, "model/latest")
    
    if args.upload:
        if args.upload == "data":
            s3.sync_local_to_s3(model_data_dir, "data")
        elif args.upload == "artifacts":
            s3.sync_local_to_s3(artifacts_dir, "model/latest")
        elif args.upload == "all":
            s3.sync_local_to_s3(model_data_dir, "data")
            s3.sync_local_to_s3(artifacts_dir, "model/latest")

if __name__ == "__main__":
    main()

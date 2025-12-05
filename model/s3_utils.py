import boto3
import os
from dotenv import load_dotenv
from botocore.exceptions import ClientError

class S3Utils:
    def __init__(self):
        load_dotenv()
        self.access_key = os.getenv("AWS_ACCESS_KEY_ID")
        self.secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        self.region = os.getenv("AWS_REGION")
        self.bucket_name = os.getenv("AWS_S3_BUCKET_NAME")
        
        if not all([self.access_key, self.secret_key, self.region, self.bucket_name]):
            print("Warning: AWS credentials not fully found in environment variables.")
            
        self.s3 = boto3.client(
            's3', 
            aws_access_key_id=self.access_key, 
            aws_secret_access_key=self.secret_key, 
            region_name=self.region
        )

    def download_file(self, remote_file_path: str, local_file_path: str) -> bool:
        os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
        try:
            print(f"Downloading {remote_file_path} from bucket {self.bucket_name}...")
            self.s3.download_file(self.bucket_name, remote_file_path, local_file_path)
            print(f"File downloaded successfully to {local_file_path}")
            return True
        except ClientError as e:
            print(f"Error downloading file from S3: {e}")
            return False
        except Exception as e:
            print(f"Unexpected error downloading file from S3: {e}")
            return False

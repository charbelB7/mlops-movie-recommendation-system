#pip install google-api-python-client
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
import io
import os
import argparse
import pickle

SCOPES = ['https://www.googleapis.com/auth/drive']
OAUTH_CREDENTIALS_FILE = os.path.expanduser('~/oauth_credentials.json')
TOKEN_FILE = os.path.expanduser('~/token.pickle')

# Shared Drive ID (optional) - only needed if using Google Workspace Shared Drives
SHARED_DRIVE_ID = None

FOLDER_IDS = {
    "training_data" : "1t9cftBdb9M2kqojwRvI5B_vrzx7vLijU",
    "test_data" : "1gnrPnhKnT0WkbQusENfIg_b7U_Rconc0",
    "root_data" : "1ghyWdBnewhUNGVrR0f4FOG7OAK2jRe__",
    "model" : "1xituxj_vutRGFWUKDKLpq7W7i0egnKVe"
}


def authenticate():
    """Authenticate using OAuth for personal Google accounts."""
    creds = None
    
    # Load existing token if available
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, 'rb') as token:
            creds = pickle.load(token)
    
    # If there are no valid credentials, get new ones
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(OAUTH_CREDENTIALS_FILE):
                print(f"Error: OAuth credentials file not found at {OAUTH_CREDENTIALS_FILE}")
                print("Please download OAuth credentials from Google Cloud Console:")
                print("1. Go to https://console.cloud.google.com/")
                print("2. Select your project")
                print("3. Go to 'APIs & Services' > 'Credentials'")
                print("4. Click 'Create Credentials' > 'OAuth client ID'")
                print("5. Choose 'Desktop application'")
                print("6. Download the JSON file and save it as ~/oauth_credentials.json")
                exit(1)
            
            flow = InstalledAppFlow.from_client_secrets_file(OAUTH_CREDENTIALS_FILE, SCOPES)
            # Use run_console() for headless servers (Linux/SSH), or run_local_server() for GUI
            try:
                # Try local server first (works on local machines with browser)
                creds = flow.run_local_server(port=0)
            except:
                # Fallback to console flow for headless environments
                print("\n" + "="*70)
                print("MANUAL AUTHENTICATION REQUIRED (No browser available)")
                print("="*70)
                print("\nPlease follow these steps:")
                print("1. Visit this URL in any browser (on any computer):")
                print("\n" + flow.authorization_url(prompt='consent')[0] + "\n")
                print("2. After authorizing, you'll be redirected to a URL")
                print("3. Copy the ENTIRE redirect URL and paste it below")
                print("="*70)
                code_url = input('\nPaste the full redirect URL here: ').strip()
                # Extract the code from the URL
                flow.fetch_token(code=code_url.split('code=')[1].split('&')[0] if 'code=' in code_url else code_url)
                creds = flow.credentials
        
        # Save credentials for next run
        with open(TOKEN_FILE, 'wb') as token:
            pickle.dump(creds, token)
    
    return creds

def upload_file(file_path, file_name, parent_folder_id, overwrite_existing=True):
    """
    Upload a file to Google Drive.
    
    Args:
        file_path: Path to the local file
        file_name: Name for the file in Google Drive
        parent_folder_id: ID of the parent folder in Google Drive
        overwrite_existing: If True, update existing file; if False, create duplicate
    """
    creds = authenticate()
    service = build('drive', 'v3', credentials=creds)

    # Check if file already exists
    existing_file_id = find_existing_file(service, file_name, parent_folder_id)
    
    if existing_file_id and overwrite_existing:
        # Update existing file
        print(f"Updating existing file: {file_name}")
        media = MediaFileUpload(file_path, resumable=True)
        
        params = {
            'fileId': existing_file_id,
            'media_body': media
        }
        
        if SHARED_DRIVE_ID is not None:
            params['supportsAllDrives'] = True
        
        service.files().update(**params).execute()
        print(f"Successfully updated: {file_name}")
    else:
        # Create new file
        print(f"Uploading new file: {file_name}")
        file_metadata = {
            'name': file_name,
            'parents': [parent_folder_id]
        }
        
        media = MediaFileUpload(file_path, resumable=True)
        
        params = {
            'body': file_metadata,
            'media_body': media
        }
        
        if SHARED_DRIVE_ID is not None:
            params['supportsAllDrives'] = True
        
        service.files().create(**params).execute()
        print(f"Successfully uploaded: {file_name}")

def upload_to_training_data(file_path, file_name, overwrite_existing=True):
    upload_file(file_path, file_name, FOLDER_IDS["training_data"], overwrite_existing)

def upload_to_test_data(file_path, file_name, overwrite_existing=True):
    upload_file(file_path, file_name, FOLDER_IDS["test_data"], overwrite_existing)

def upload_to_root_data(file_path, file_name, overwrite_existing=True):
    upload_file(file_path, file_name, FOLDER_IDS["root_data"], overwrite_existing)

def upload_to_model(file_path, file_name, overwrite_existing=True):
    upload_file(file_path, file_name, FOLDER_IDS["model"], overwrite_existing)

def find_existing_folder(service, folder_name, parent_folder_id):
    """Find an existing folder by name in the parent folder."""
    query = f"'{parent_folder_id}' in parents and name='{folder_name}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
    
    # Prepare parameters for API call
    params = {
        'q': query,
        'fields': "files(id, name)"
    }
    
    # Add shared drive support if configured
    if SHARED_DRIVE_ID is not None:
        params['supportsAllDrives'] = True
        params['includeItemsFromAllDrives'] = True
    
    results = service.files().list(**params).execute()
    files = results.get('files', [])
    return files[0]['id'] if files else None

def find_existing_file(service, file_name, parent_folder_id):
    """Find an existing file by name in the parent folder."""
    query = f"'{parent_folder_id}' in parents and name='{file_name}' and trashed=false"
    
    # Prepare parameters for API call
    params = {
        'q': query,
        'fields': "files(id, name)"
    }
    
    # Add shared drive support if configured
    if SHARED_DRIVE_ID is not None:
        params['supportsAllDrives'] = True
        params['includeItemsFromAllDrives'] = True
    
    results = service.files().list(**params).execute()
    files = results.get('files', [])
    return files[0]['id'] if files else None

def create_or_get_folder(service, folder_name, parent_folder_id):
    """Create a folder in Google Drive or return existing folder ID."""
    # First check if folder already exists
    existing_folder_id = find_existing_folder(service, folder_name, parent_folder_id)
    if existing_folder_id:
        print(f"Using existing folder: {folder_name}")
        return existing_folder_id
    
    # Create new folder if it doesn't exist
    print(f"Creating new folder: {folder_name}")
    file_metadata = {
        'name': folder_name,
        'mimeType': 'application/vnd.google-apps.folder',
        'parents': [parent_folder_id]
    }
    
    # Prepare parameters for API call
    params = {
        'body': file_metadata,
        'fields': 'id'
    }
    
    # Add shared drive support if configured
    if SHARED_DRIVE_ID is not None:
        params['supportsAllDrives'] = True
    
    folder = service.files().create(**params).execute()
    return folder.get('id')

def upload_folder_to_root_data(local_folder_path, overwrite_existing=True):
    """
    Upload the contents of a local folder directly to the root_data directory in Google Drive.
    This uploads the folder contents without creating an additional subfolder.
    
    Args:
        local_folder_path (str): Path to the local folder to upload
        overwrite_existing (bool): If True, update existing files; if False, skip existing files
    """
    creds = authenticate()
    service = build('drive', 'v3', credentials=creds)
    
    # Get the root_data folder ID
    root_folder_id = FOLDER_IDS["root_data"]
    
    # Upload the folder contents directly to root_data (not creating a subfolder)
    upload_folder_contents(service, local_folder_path, root_folder_id, overwrite_existing)

def upload_folder_contents(service, local_path, parent_folder_id, overwrite_existing=True):
    """
    Upload the contents of a local folder directly to the specified parent folder in Google Drive.
    This uploads the folder contents without creating an additional subfolder.
    
    Args:
        service: Google Drive service object
        local_path (str): Local path to upload contents from
        parent_folder_id (str): Google Drive folder ID where to upload contents
        overwrite_existing (bool): If True, update existing files; if False, skip existing files
    """
    if not os.path.exists(local_path):
        print(f"Error: Local path {local_path} does not exist")
        return
    
    # List all items in the local folder
    try:
        items = os.listdir(local_path)
    except PermissionError:
        print(f"Error: Permission denied accessing {local_path}")
        return
    
    print(f"Uploading contents of {local_path} to Google Drive...")
    
    for item in items:
        item_path = os.path.join(local_path, item)
        
        if os.path.isdir(item_path):
            # Create subfolder and upload its contents recursively
            print(f"Uploading subfolder: {item}")
            upload_folder_recursive(service, item_path, parent_folder_id, overwrite_existing)
        else:
            # Upload file directly to parent folder
            print(f"Processing file: {item}")
            try:
                # Check if file already exists
                existing_file_id = find_existing_file(service, item, parent_folder_id)
                
                if existing_file_id:
                    if overwrite_existing:
                        # Update existing file
                        print(f"Updating existing file: {item}")
                        media = MediaFileUpload(item_path, resumable=True)
                        
                        # Prepare parameters for API call
                        params = {
                            'fileId': existing_file_id,
                            'media_body': media
                        }
                        
                        # Add shared drive support if configured
                        if SHARED_DRIVE_ID is not None:
                            params['supportsAllDrives'] = True
                        
                        service.files().update(**params).execute()
                        print(f"Successfully updated: {item}")
                    else:
                        # Skip existing file
                        print(f"Skipping existing file: {item}")
                else:
                    # Create new file
                    print(f"Uploading new file: {item}")
                    file_metadata = {
                        'name': item,
                        'parents': [parent_folder_id]
                    }
                    
                    # Use MediaFileUpload for file uploads
                    media = MediaFileUpload(item_path, resumable=True)
                    
                    # Prepare parameters for API call
                    params = {
                        'body': file_metadata,
                        'media_body': media,
                        'fields': 'id'
                    }
                    
                    # Add shared drive support if configured
                    if SHARED_DRIVE_ID is not None:
                        params['supportsAllDrives'] = True
                    
                    service.files().create(**params).execute()
                    print(f"Successfully uploaded: {item}")
            except Exception as e:
                print(f"Error processing {item}: {str(e)}")
    
    print(f"Completed uploading contents from {os.path.basename(local_path)}")

def upload_folder_recursive(service, local_path, parent_folder_id, overwrite_existing=True):
    """
    Recursively upload a folder and its contents to Google Drive.
    
    Args:
        service: Google Drive service object
        local_path (str): Local path to upload
        parent_folder_id (str): Google Drive folder ID where to upload
        overwrite_existing (bool): If True, update existing files; if False, skip existing files
    """
    if not os.path.exists(local_path):
        print(f"Error: Local path {local_path} does not exist")
        return
    
    # Get the folder name from the path
    folder_name = os.path.basename(local_path)
    
    # Create or get existing folder in Google Drive
    drive_folder_id = create_or_get_folder(service, folder_name, parent_folder_id)
    
    # List all items in the local folder
    try:
        items = os.listdir(local_path)
    except PermissionError:
        print(f"Error: Permission denied accessing {local_path}")
        return
    
    for item in items:
        item_path = os.path.join(local_path, item)
        
        if os.path.isdir(item_path):
            # Recursively upload subfolder
            print(f"Uploading subfolder: {item}")
            upload_folder_recursive(service, item_path, drive_folder_id, overwrite_existing)
        else:
            # Upload or update file
            print(f"Processing file: {item}")
            try:
                # Check if file already exists
                existing_file_id = find_existing_file(service, item, drive_folder_id)
                
                if existing_file_id:
                    if overwrite_existing:
                        # Update existing file
                        print(f"Updating existing file: {item}")
                        media = MediaFileUpload(item_path, resumable=True)
                        
                        # Prepare parameters for API call
                        params = {
                            'fileId': existing_file_id,
                            'media_body': media
                        }
                        
                        # Add shared drive support if configured
                        if SHARED_DRIVE_ID is not None:
                            params['supportsAllDrives'] = True
                        
                        service.files().update(**params).execute()
                        print(f"Successfully updated: {item}")
                    else:
                        # Skip existing file
                        print(f"Skipping existing file: {item}")
                else:
                    # Create new file
                    print(f"Uploading new file: {item}")
                    file_metadata = {
                        'name': item,
                        'parents': [drive_folder_id]
                    }
                    
                    # Use MediaFileUpload for file uploads
                    media = MediaFileUpload(item_path, resumable=True)
                    
                    # Prepare parameters for API call
                    params = {
                        'body': file_metadata,
                        'media_body': media,
                        'fields': 'id'
                    }
                    
                    # Add shared drive support if configured
                    if SHARED_DRIVE_ID is not None:
                        params['supportsAllDrives'] = True
                    
                    service.files().create(**params).execute()
                    print(f"Successfully uploaded: {item}")
            except Exception as e:
                print(f"Error processing {item}: {str(e)}")
    
    print(f"Completed uploading folder: {folder_name}")

def list_folder_contents(service, folder_id):
    """List all items (files & subfolders) inside a folder."""
    query = f"'{folder_id}' in parents and trashed=false"
    
    # Prepare parameters for API call
    params = {
        'q': query,
        'fields': "files(id, name, mimeType)"
    }
    
    # Add shared drive support if configured
    if SHARED_DRIVE_ID is not None:
        params['supportsAllDrives'] = True
        params['includeItemsFromAllDrives'] = True
    
    results = service.files().list(**params).execute()
    return results.get('files', [])

def download_file(service, file_id, file_name, local_path):
    """Download a single file by ID."""
    # Prepare parameters for API call
    params = {'fileId': file_id}
    
    # Add shared drive support if configured
    if SHARED_DRIVE_ID is not None:
        params['supportsAllDrives'] = True
    
    request = service.files().get_media(**params)
    file_path = os.path.join(local_path, file_name)
    os.makedirs(local_path, exist_ok=True)
    with io.FileIO(file_path, 'wb') as fh:
        downloader = MediaIoBaseDownload(fh, request)
        done = False
        while not done:
            status, done = downloader.next_chunk()
            if status:
                print(f"Downloading {file_name}: {int(status.progress() * 100)}%")
    print(f"Downloaded: {file_path}")

def download_folder(service, folder_id, local_path):
    """Recursively download all files from the given Drive folder."""
    os.makedirs(local_path, exist_ok=True)
    items = list_folder_contents(service, folder_id)

    for item in items:
        if item['mimeType'] == 'application/vnd.google-apps.folder':
            # Subfolder → recurse
            subfolder_path = os.path.join(local_path, item['name'])
            download_folder(service, item['id'], subfolder_path)
        else:
            # File → download
            download_file(service, item['id'], item['name'], local_path)

def download_drive_data(local_path):
    creds = authenticate()
    service = build('drive', 'v3', credentials=creds)
    download_folder(service, FOLDER_IDS["root_data"], local_path)

def download_drive_model(local_path):
    creds = authenticate()
    service = build('drive', 'v3', credentials=creds)
    download_folder(service, FOLDER_IDS["model"], local_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", type=str, required=True, choices=["download", "upload_folder"])
    ap.add_argument("--data_path", type=str, required=False, default="./milestone2/model/data")
    ap.add_argument("--model_path", type=str, required=False, default="./milestone2/service/artifacts")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing files when uploading folder (default: True)")
    ap.add_argument("--skip_existing", action="store_true", help="Skip existing files when uploading folder")
    
    args = ap.parse_args()
    
    if args.action == "download":
        download_drive_data(args.data_path)
        download_drive_model(args.model_path)
    elif args.action == "upload_folder":
        # Determine overwrite behavior
        if args.skip_existing:
            overwrite_existing = False
            print(f"Uploading folder: {args.file_path} (skipping existing files)")
        else:
            overwrite_existing = True
            print(f"Uploading folder: {args.file_path} (overwriting existing files)")
        
        upload_folder_to_root_data(args.file_path, overwrite_existing)
    
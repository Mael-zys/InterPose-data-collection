from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from google.oauth2 import service_account
import os

def upload_files_to_drive(file_paths, folder_id, custom_filenames=None):
    """
    Upload multiple files to a specific Google Drive folder using a service account.
    
    Args:
        file_paths (list): Local paths of the files to be uploaded
        folder_id (str): Google Drive folder ID
        custom_filenames (list, optional): Custom filenames to use when uploading.
                                          If provided, must have same length as file_paths.
    """
    # Path to service account key file
    SERVICE_ACCOUNT_FILE = 'service-account-key.json'
    
    # Define the scopes
    SCOPES = ['https://www.googleapis.com/auth/drive']
    
    # Authenticate using service account
    credentials = service_account.Credentials.from_service_account_file(
        SERVICE_ACCOUNT_FILE, scopes=SCOPES)
    
    # Build the Drive service
    service = build('drive', 'v3', credentials=credentials)
    
    # Get existing files in the folder
    results = service.files().list(
        q=f"'{folder_id}' in parents and trashed=false",
        fields="files(id, name)"
    ).execute()
    
    existing_files = {file['name']: file['id'] for file in results.get('files', [])}
    
    uploaded_links = {}
    
    # Use default filenames if custom ones are not provided
    if custom_filenames is None:
        custom_filenames = [os.path.basename(path) for path in file_paths]
    
    # Ensure we have the same number of custom filenames as file paths
    if len(custom_filenames) != len(file_paths):
        raise ValueError("Number of custom filenames must match number of file paths")
    
    for i, path in enumerate(file_paths):
        # Use custom filename or default to original filename
        filename = custom_filenames[i]
        original_filename = os.path.basename(path)
        
        # Delete the file if it already exists
        if filename in existing_files:
            service.files().delete(fileId=existing_files[filename]).execute()
            print(f"{filename} already exists and has been deleted.")
        
        # Upload the new file
        file_metadata = {
            'name': filename,
            'parents': [folder_id]
        }
        
        media = MediaFileUpload(path, resumable=True)
        file = service.files().create(
            body=file_metadata,
            media_body=media,
            fields='id,webViewLink'
        ).execute()
        
        # Set public read permission
        permission = {
            'type': 'anyone',
            'role': 'reader'
        }
        service.permissions().create(
            fileId=file['id'],
            body=permission
        ).execute()
        
        uploaded_links[filename] = file['webViewLink']
        if filename != original_filename:
            print(f"{original_filename} uploaded as {filename}: {file['webViewLink']}")
        else:
            print(f"{filename} uploaded successfully: {file['webViewLink']}")
    
    return uploaded_links

if __name__ == "__main__":
    # Example usage with default filenames
    files = ['output/test0.mp4', 'output/test1.mp4']
    folder_id = 'your google drive folder id'  # Replace with your actual folder ID
    
    # Example usage with custom filenames
    custom_names = ['renamed_test0.mp4', 'renamed_test1.mp4']
    links = upload_files_to_drive(files, folder_id, custom_names)
    
    # # Use default filenames (derived from file paths)
    # links = upload_files_to_drive(files, folder_id)
    
    print("\nPreview links of all uploaded files:")
    for name, link in links.items():
        print(f"{name}: {link}")
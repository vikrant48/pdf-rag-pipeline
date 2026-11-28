import os
import logging
from typing import Tuple, Optional
from urllib.parse import quote

logger = logging.getLogger(__name__)

ENDPOINT_URL = os.getenv("SUPABASE_S3_ENDPOINT")
ACCESS_KEY = os.getenv("SUPABASE_S3_ACCESS_KEY")
SECRET_KEY = os.getenv("SUPABASE_S3_SECRET_KEY")
BUCKET = os.getenv("SUPABASE_S3_BUCKET", "RAG_DOCUMENTS")
PUBLIC_URL_PREFIX = os.getenv("SUPABASE_S3_PUBLIC_URL_PREFIX")
# boto3 needs a region string even for custom endpoints; Supabase shows it in the S3 settings
REGION = os.getenv("SUPABASE_S3_REGION", "us-east-1")

def get_s3_client():
    """Returns a boto3 S3 client configured for Supabase storage."""
    if not (ENDPOINT_URL and ACCESS_KEY and SECRET_KEY):
        logger.warning("Supabase S3 credentials are not fully defined in .env. Falling back to local storage.")
        return None
    try:
        import boto3
        from botocore.client import Config
        s3 = boto3.client(
            's3',
            endpoint_url=ENDPOINT_URL,
            aws_access_key_id=ACCESS_KEY,
            aws_secret_access_key=SECRET_KEY,
            config=Config(signature_version='s3v4'),
            region_name=REGION
        )
        return s3
    except Exception as e:
        logger.error(f"Error creating boto3 S3 client: {e}")
        return None

def upload_pdf_to_s3(file_bytes: bytes, filename: str, doc_id: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """
    Uploads document bytes to the Supabase S3 bucket.
    The object key is "<doc_id>/<filename>" so different files that share a
    filename never overwrite each other, and identical files share one object.
    Returns a tuple of (s3_key, public_url).
    """
    s3_client = get_s3_client()
    if not s3_client:
        logger.warning(f"S3 client not initialized. PDF {filename} will only be stored locally.")
        return None, None

    s3_key = f"{doc_id}/{filename}" if doc_id else filename
    try:
        logger.info(f"Uploading '{filename}' to S3 bucket '{BUCKET}' as '{s3_key}'...")
        s3_client.put_object(
            Bucket=BUCKET,
            Key=s3_key,
            Body=file_bytes,
            ContentType='application/pdf'
        )
        public_url = None
        if PUBLIC_URL_PREFIX:
            public_url = f"{PUBLIC_URL_PREFIX.rstrip('/')}/{quote(s3_key)}"
        logger.info(f"Upload complete. S3 Key: '{s3_key}' | Public URL: '{public_url}'")
        return s3_key, public_url
    except Exception as e:
        logger.error(f"Failed to upload '{filename}' to S3: {e}")
        return None, None

def delete_from_s3(s3_key: str) -> bool:
    """Deletes one object from the bucket. Returns True on success."""
    s3_client = get_s3_client()
    if not s3_client or not s3_key:
        return False
    try:
        s3_client.delete_object(Bucket=BUCKET, Key=s3_key)
        logger.info(f"Deleted S3 object '{s3_key}' from bucket '{BUCKET}'.")
        return True
    except Exception as e:
        logger.error(f"Failed to delete '{s3_key}' from S3: {e}")
        return False

def download_pdf_from_s3(s3_key: str, dest_path: str) -> bool:
    """
    Downloads an object from the Supabase S3 bucket to dest_path.
    Returns True on success, False otherwise.
    """
    s3_client = get_s3_client()
    if not s3_client or not s3_key:
        return False
    try:
        os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
        logger.info(f"Downloading S3 object '{s3_key}' from bucket '{BUCKET}' to '{dest_path}'...")
        s3_client.download_file(BUCKET, s3_key, dest_path)
        return True
    except Exception as e:
        logger.error(f"Failed to download '{s3_key}' from S3: {e}")
        return False

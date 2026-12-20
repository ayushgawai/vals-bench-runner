"""AWS S3 artifact store."""

from typing import Optional


class S3Store:
    """Stores artifacts in AWS S3."""

    def __init__(self, bucket: str, region: str = "us-east-1", prefix: str = "vals-bench"):
        self.bucket = bucket
        self.region = region
        self.prefix = prefix
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import boto3
                self._client = boto3.client("s3", region_name=self.region)
            except ImportError:
                raise ImportError(
                    "boto3 required for S3. Install: pip install boto3"
                )
        return self._client

    def upload(self, key: str, data: str, content_type: str = "application/json") -> str:
        client = self._get_client()
        full_key = f"{self.prefix}/{key}"
        client.put_object(
            Bucket=self.bucket,
            Key=full_key,
            Body=data.encode("utf-8"),
            ContentType=content_type,
        )
        return f"s3://{self.bucket}/{full_key}"

    def download(self, key: str) -> str:
        client = self._get_client()
        full_key = f"{self.prefix}/{key}"
        obj = client.get_object(Bucket=self.bucket, Key=full_key)
        return obj["Body"].read().decode("utf-8")

    def list(self, prefix: str = "") -> list[str]:
        client = self._get_client()
        full_prefix = f"{self.prefix}/{prefix}" if prefix else self.prefix
        response = client.list_objects_v2(Bucket=self.bucket, Prefix=full_prefix)
        if "Contents" not in response:
            return []
        return [
            obj["Key"].replace(self.prefix + "/", "")
            for obj in response["Contents"]
        ]

    def delete(self, key: str) -> bool:
        client = self._get_client()
        full_key = f"{self.prefix}/{key}"
        try:
            client.delete_object(Bucket=self.bucket, Key=full_key)
            return True
        except Exception:
            return False

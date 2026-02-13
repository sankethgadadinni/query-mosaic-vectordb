"""High-level helpers for Azure Databricks Mosaic AI Vector Search workflows."""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Iterable, Mapping, MutableMapping, Sequence
from urllib.request import urlopen

from databricks.vector_search.client import VectorSearchClient, VectorSearchIndex

try:  # Azure Blob Storage support is optional.
    from azure.storage.blob import BlobClient  # type: ignore
except ImportError:  # pragma: no cover
    BlobClient = None  # type: ignore


class VectorSearchConfigurationError(RuntimeError):
    """Raised when mandatory configuration for the Databricks client is missing."""


class MosaicVectorDBManager:
    """Manage endpoint creation, indexing, and querying for Mosaic AI Vector Search."""

    def __init__(
        self,
        *,
        workspace_url: str,
        personal_access_token: str | None = None,
        service_principal_client_id: str | None = None,
        service_principal_client_secret: str | None = None,
        azure_tenant_id: str | None = None,
        default_endpoint_name: str | None = None,
        endpoint_type: str = "STANDARD",
        default_pipeline_type: str = "TRIGGERED",
    ) -> None:
        self._client = self._build_client(
            workspace_url=workspace_url,
            personal_access_token=personal_access_token,
            service_principal_client_id=service_principal_client_id,
            service_principal_client_secret=service_principal_client_secret,
            azure_tenant_id=azure_tenant_id,
        )
        self._default_endpoint_name = default_endpoint_name
        self._endpoint_type = endpoint_type
        self._default_pipeline_type = default_pipeline_type

    @property
    def client(self) -> VectorSearchClient:
        return self._client

    def create_index_from_unity_catalog_table(
        self,
        *,
        endpoint_name: str | None = None,
        index_name: str,
        catalog: str,
        schema: str,
        table: str,
        primary_key: str,
        embedding_source_column: str,
        embedding_model_endpoint_name: str,
        columns_to_skip: Sequence[str] | None = None,
        pipeline_type: str | None = None,
        wait_for_index_seconds: int = 1800,
    ) -> Mapping[str, Any]:
        """Create or return a Delta Sync index backed by a Unity Catalog Delta table."""

        source_table_name = f"{catalog}.{schema}.{table}"
        resolved_endpoint = self._resolve_endpoint_name(endpoint_name)
        self._ensure_endpoint(resolved_endpoint)

        if self.client.index_exists(endpoint_name=resolved_endpoint, index_name=index_name):
            return self.client.get_index(
                endpoint_name=resolved_endpoint, index_name=index_name
            ).describe()

        index = self.client.create_delta_sync_index(
            endpoint_name=resolved_endpoint,
            index_name=index_name,
            source_table_name=source_table_name,
            pipeline_type=pipeline_type or self._default_pipeline_type,
            primary_key=primary_key,
            embedding_source_column=embedding_source_column,
            embedding_model_endpoint_name=embedding_model_endpoint_name,
            columns_to_skip=list(columns_to_skip or ()),
        )
        return self._wait_for_index(index, timeout_seconds=wait_for_index_seconds)

    def create_index_from_blob_files(
        self,
        *,
        endpoint_name: str | None = None,
        index_name: str,
        blob_urls: Sequence[str],
        catalog: str,
        schema: str,
        table: str,
        primary_key: str,
        embedding_source_column: str,
        embedding_model_endpoint_name: str,
        columns_to_skip: Sequence[str] | None = None,
        chunk_size: int = 2000,
        chunk_overlap: int = 200,
        overwrite_table: bool = True,
        azure_storage_credential: str | None = None,
        wait_for_index_seconds: int = 1800,
    ) -> Mapping[str, Any]:
        """Read blobs, land them in a Unity Catalog table, then build a Delta Sync index."""

        self.ingest_blobs_to_table(
            blob_urls=blob_urls,
            catalog=catalog,
            schema=schema,
            table=table,
            primary_key=primary_key,
            text_column=embedding_source_column,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            overwrite=overwrite_table,
            azure_storage_credential=azure_storage_credential,
        )
        return self.create_index_from_unity_catalog_table(
            endpoint_name=endpoint_name,
            index_name=index_name,
            catalog=catalog,
            schema=schema,
            table=table,
            primary_key=primary_key,
            embedding_source_column=embedding_source_column,
            embedding_model_endpoint_name=embedding_model_endpoint_name,
            columns_to_skip=columns_to_skip,
            wait_for_index_seconds=wait_for_index_seconds,
        )

    def ingest_blobs_to_table(
        self,
        *,
        blob_urls: Sequence[str],
        catalog: str,
        schema: str,
        table: str,
        primary_key: str,
        text_column: str,
        chunk_size: int = 2000,
        chunk_overlap: int = 200,
        overwrite: bool = True,
        azure_storage_credential: str | None = None,
        spark_session: Any | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Download blobs, optionally chunk them, and write them into a Unity Catalog table."""

        spark = spark_session or self._get_spark_session()
        if spark is None:
            raise RuntimeError("A Spark session is required to ingest data into Unity Catalog tables.")

        rows = []
        next_id = 0
        for url in blob_urls:
            raw_bytes = self._download_blob(url=url, credential=azure_storage_credential)
            text = raw_bytes.decode("utf-8")
            for chunk in self._chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
                row = {primary_key: f"{next_id}", text_column: chunk}
                if extra_metadata:
                    row.update(extra_metadata)
                rows.append(row)
                next_id += 1

        if not rows:
            raise ValueError("No rows ingested from the provided blob URLs.")

        df = spark.createDataFrame(rows)
        mode = "overwrite" if overwrite else "append"
        table_name = f"{catalog}.{schema}.{table}"
        df.write.mode(mode).saveAsTable(table_name)
        return table_name

    def query_index(
        self,
        *,
        endpoint_name: str | None = None,
        index_name: str,
        num_results: int = 5,
        query_text: str | None = None,
        query_vector: Sequence[float] | None = None,
        columns: Sequence[str] | None = None,
        filters: Mapping[str, Any] | None = None,
        query_type: str = "ANN",
        reranker: str | None = None,
    ) -> Mapping[str, Any]:
        """Run ANN or hybrid similarity search against an existing Mosaic AI vector index."""

        if not query_text and query_vector is None:
            raise ValueError("Provide query_text or query_vector.")

        resolved_endpoint = self._resolve_endpoint_name(endpoint_name)
        index = self.client.get_index(endpoint_name=resolved_endpoint, index_name=index_name)

        query_kwargs: dict[str, Any] = {
            "num_results": num_results,
            "columns": list(columns or []),
            "filters": filters,
            "query_type": query_type,
            "query_text": query_text,
            "query_vector": list(query_vector) if query_vector is not None else None,
            "reranker": reranker,
        }
        cleaned_kwargs = {k: v for k, v in query_kwargs.items() if v not in (None, [], {})}
        return index.similarity_search(**cleaned_kwargs)

    def list_indexes(self, *, endpoint_name: str | None = None) -> Sequence[Mapping[str, Any]]:
        """Return metadata for all indexes under the specified endpoint."""

        resolved_endpoint = self._resolve_endpoint_name(endpoint_name)
        return self.client.list_indexes(endpoint_name=resolved_endpoint)

    def _resolve_endpoint_name(self, endpoint_name: str | None) -> str:
        if endpoint_name:
            return endpoint_name
        if self._default_endpoint_name:
            return self._default_endpoint_name
        raise ValueError("Provide endpoint_name or configure default_endpoint_name in the manager.")

    def _ensure_endpoint(self, endpoint_name: str, *, wait_timeout_seconds: int = 1200) -> None:
        if not self.client.endpoint_exists(endpoint_name=endpoint_name):
            self.client.create_endpoint(name=endpoint_name, endpoint_type=self._endpoint_type)

        self.client.wait_for_endpoint(
            endpoint_name=endpoint_name,
            timeout=timedelta(seconds=wait_timeout_seconds),
        )

    @staticmethod
    def _wait_for_index(
        index: VectorSearchIndex, *, timeout_seconds: int = 1800, poll_interval_seconds: int = 15
    ) -> Mapping[str, Any]:
        index.wait_until_ready(
            timeout=timedelta(seconds=timeout_seconds),
            poll_interval=timedelta(seconds=poll_interval_seconds),
        )
        return index.describe()

    @staticmethod
    def _chunk_text(
        text: str, *, chunk_size: int = 2000, chunk_overlap: int = 200
    ) -> Iterable[str]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        start = 0
        text_length = len(text)
        while start < text_length:
            end = min(text_length, start + chunk_size)
            yield text[start:end]
            start = end - chunk_overlap if chunk_overlap else end

    @staticmethod
    def _get_spark_session() -> Any | None:
        spark = globals().get("spark")
        if spark is not None:
            return spark
        try:
            from pyspark.sql import SparkSession  # type: ignore
        except ImportError:
            return None
        return SparkSession.getActiveSession()

    @staticmethod
    def _download_blob(*, url: str, credential: str | None = None) -> bytes:
        if credential:
            if BlobClient is None:
                raise RuntimeError(
                    "azure-storage-blob is required to authenticate with Azure Blob Storage."
                )
            blob = BlobClient.from_blob_url(blob_url=url, credential=credential)
            downloader = blob.download_blob()
            return downloader.readall()

        with urlopen(url) as response:  # nosec B310 - trusted user-provided URLs with SAS tokens
            return response.read()

    @staticmethod
    def _build_client(
        *,
        workspace_url: str,
        personal_access_token: str | None = None,
        service_principal_client_id: str | None = None,
        service_principal_client_secret: str | None = None,
        azure_tenant_id: str | None = None,
        **extra: Any,
    ) -> VectorSearchClient:
        auth_args: MutableMapping[str, Any] = {"workspace_url": workspace_url, **extra}
        if personal_access_token:
            auth_args["personal_access_token"] = personal_access_token
        elif (
            service_principal_client_id
            and service_principal_client_secret
            and azure_tenant_id
        ):
            auth_args.update(
                {
                    "service_principal_client_id": service_principal_client_id,
                    "service_principal_client_secret": service_principal_client_secret,
                    "azure_tenant_id": azure_tenant_id,
                }
            )
        else:
            raise VectorSearchConfigurationError(
                "Provide either a personal access token or Azure service principal credentials."
            )

        return VectorSearchClient(**auth_args)


__all__ = ["MosaicVectorDBManager", "VectorSearchConfigurationError"]

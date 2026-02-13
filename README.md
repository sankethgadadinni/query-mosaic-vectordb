# Mosaic Vector DB Helpers

`MosaicVectorDBManager` wraps the official `databricks.vector_search` client so you can:

- authenticate with either a personal access token (PAT) or an Azure service principal
- provision Mosaic AI Vector Search endpoints/indexes backed by Unity Catalog Delta tables
- ingest raw documents from Azure Blob Storage/SAS links into Unity Catalog tables
- query existing or newly created indexes via `similarity_search`

## Installation

```
pip install databricks-vectorsearch azure-storage-blob
```

The Azure package is optional but required when you need to authenticate to private blob containers with an account key, SAS token, or service principal.

Copy the environment template and fill in your workspace- and credential-specific values:

```
cp .env.example .env
```

Open `.env` in your editor and replace the placeholder values (`WORKSPACE_URL`, `PERSONAL_ACCESS_TOKEN` or the service-principal trio, etc.) so the examples below can pull configuration via `os.environ` if desired.

## Usage

### 1. Initialize the manager

```python
from src.mosaic_vector_db import MosaicVectorDBManager

manager = MosaicVectorDBManager(
    workspace_url="https://adb-<workspace>.azuredatabricks.net",
    personal_access_token="dapi...",
    default_endpoint_name="prod-vector-endpoint",
)
```

or using a service principal:

```python
manager = MosaicVectorDBManager(
    workspace_url="https://adb-<workspace>.azuredatabricks.net",
    service_principal_client_id="00000000-0000-0000-0000-000000000000",
    service_principal_client_secret="***",
    azure_tenant_id="11111111-2222-3333-4444-555555555555",
)
```

### 2. Create an index from a Unity Catalog table

```python
manager.create_index_from_unity_catalog_table(
    index_name="uc_docs_index",
    catalog="main",
    schema="documentation",
    table="chunks",
    primary_key="chunk_id",
    embedding_source_column="chunk_text",
    embedding_model_endpoint_name="databricks-bge-large",
    columns_to_skip=["raw_json"],
)
```

### 3. Convert blob files into a Delta table + index

```python
manager.create_index_from_blob_files(
    index_name="blob_docs_index",
    blob_urls=[
        "https://<account>.blob.core.windows.net/public/manual.md",
        "https://<account>.blob.core.windows.net/public/faq.txt?<sas>",
    ],
    catalog="main",
    schema="raw_docs",
    table="blob_chunks",
    primary_key="doc_id",
    embedding_source_column="chunk_text",
    embedding_model_endpoint_name="databricks-bge-large",
    chunk_size=1500,
    chunk_overlap=150,
    azure_storage_credential="sv=2024-01-01&ss=bfqt&...",
)
```

This helper downloads each blob, chunks the text, writes it to `main.raw_docs.blob_chunks` via Spark, and then provisions the Mosaic AI Delta Sync index.

### 4. Query an index

```python
response = manager.query_index(
    index_name="blob_docs_index",
    query_text="How do I rotate cluster credentials?",
    num_results=3,
    columns=["doc_id", "chunk_text"],
    filters={"metadata.source": {"equals": "faq"}},
)
```

`query_vector` can be supplied instead of or in addition to `query_text`, and the call exposes `query_type`, `reranker`, and `columns` documented by `VectorSearchIndex.similarity_search`.

## Notes

- Blob ingestion requires a Spark session (Databricks notebook or job) to materialize Unity Catalog tables.
- `azure_storage_credential` can be an account key, SAS token, or `azure.identity` credential supported by `BlobClient.from_blob_url`.
- For production, consider adding retries and monitoring around `_download_blob`, Spark writes, and index creation jobs.

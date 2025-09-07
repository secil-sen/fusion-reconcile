# Fusion Reconcile

Finalization and chunking service for the Arya HI RAG pipeline. It takes aligned utterances or a temporary raw transcript input, produces normalized chunks and a finalized JSONL, and writes to local storage or S3.

## Features

-   Deterministic chunking and finalization to JSONL
    
-   Pluggable output locations: local paths or S3
    
-   Optional compression: gzip or zstd
    
-   Temporary adapter to run finalize directly from a raw transcript JSON until the upstream alignment service is ready
    
-   Optional RAG notify hook
    

## Requirements

-   Python 3.9 to 3.12
    
-   Poetry
    
-   Dependencies pinned in `pyproject.toml`, including:
    
    -   `httpx >= 0.28.1, < 0.29.0`
        
    -   `arya-common` from your Git repo with extras as needed (`s3`, `zstd`)
        
    -   `sentence-transformers` for chunking tests and embedding based steps
        

## Installation

```bash
# from project root
poetry env use 3.11
poetry install
```

If you keep `sentence-transformers` in a Poetry group called `embeddings`:

```bash
poetry install --with embeddings
```

Or add it directly:

```bash
poetry add sentence-transformers
```

Add `arya-common` from Git if not already present:

```bash
# update the tag or SHA to your latest
poetry add "arya-common[s3,zstd] @ git+ssh://git@github.com/secil-sen/arya-common.git@v0.1.6"
```

## Configuration

Set these environment variables as needed.

Output location:

-   `OBJECT_BASE_URI`  
    Examples:
    
    -   Local: `out://final`
        
    -   S3: `s3://<bucket>/final`
        

If you use `out://`:

-   Local mapping: `OUT_LOCAL_ROOT=./out`
    
-   S3 mapping: `OUT_S3_BUCKET=<bucket>`, `OUT_S3_PREFIX=final`
    

Compression:

-   `FINAL_COMPRESSION` in `{none, gzip}`   

Optional notify:

-   `RAG_BASE_URL` to enable notify after finalize, if your pipeline integrates with a downstream RAG ingest service.
    

AWS credentials for S3:

-   `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`
    

## Usage

### Run the service

```bash
poetry run uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
```

### CLI script

A small script entrypoint is exposed for local runs:

```bash
poetry run finalize
```

### Programmatic use from aligned utterances

```python
from finalize_pipeline import run_finalize

res = run_finalize(
    meeting_id="mtg_001",
    org_id="org_arya",
    version=None,
    aligned=my_aligned_utterances,
    include_topic_blocks=True,
    notify_rag=False,
)
print(res.object_uri, res.count, res.version)
```

`object_uri` will look like:

-   Local: `./out/final/{org_id}/{meeting_id}/v{n}/final.jsonl[.zst|.gz]`
    
-   S3: `s3://<bucket>/final/{org_id}/{meeting_id}/v{n}/final.jsonl[.zst|.gz]`
    

## Temporary adapter: finalize from raw transcript JSON

Until the alignment service is plugged in, a temporary adapter is available in `finalize_pipeline.py`:

```python
# run_finalize_from_transcript(
#   transcript_path, meeting_id, org_id, include_topic_blocks=True, notify_rag=False, version=None
# )
from finalize_pipeline import run_finalize_from_transcript

res = run_finalize_from_transcript(
    transcript_path="transcript_V7.json",
    meeting_id="mtg_demo",
    org_id="org_demo",
)
print(res.object_uri)
```

The adapter reads the raw JSON, converts items into lightweight utterance objects with `start_ms`, `end_ms`, `speaker_id`, `speaker_name`, `text_original`, and feeds them into `run_finalize`. You can remove this adapter once the upstream provides `AlignedUtterance` directly.

## Tests

There is a temporary test that chunks a full transcript end to end from a raw JSON, to validate the finalize path without the alignment service.

-   File: `tests/test_reconcile_full_transcript.py`
    
-   Purpose: load `transcript_V7.json`, call the temporary adapter, ensure a finalized JSONL is produced at the configured location
    
-   This test requires `sentence-transformers`  
    Install with `poetry install --with embeddings` or `poetry add sentence-transformers`
    

Example test run:

```bash
export OBJECT_BASE_URI="out://final"
export OUT_LOCAL_ROOT="./out"
export FINAL_COMPRESSION="gzip"

poetry run pytest -q
```

## Troubleshooting

-   If Poetry complains about `httpx` versions, align to `>=0.28.1,<0.29.0` in all dependent projects.
     
-   If writing to S3 fails, verify AWS credentials and the `OUT_S3_BUCKET` mapping when using `out://`.
    
-   If the adapter skips lines, check timestamps and ensure `end_ms >= start_ms`.
    

## Notes

-   The temporary adapter and the temporary full transcript test can be removed once the upstream alignment is integrated.
    
-   Keep `arya-common` up to date, since storage behavior and compression support live there.
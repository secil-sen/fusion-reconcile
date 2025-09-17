
# Created by Secil Sen
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from arya_common.storage import write_jsonl as storage_write_jsonl
from azure.storage.blob import BlobServiceClient  # type: ignore
from arya_common.rag_notify import RAGNotifier
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()
from core.types import AlignedUtterance, Chunk, FinalizeResult
from core.utils import ensure_monotonic_times, get_tokenizer
from core.normalizer import normalize_chunks
from core.chunking import chunk_turn_window, chunk_topic_block
from core.summarizer import make_summarizer

# Environment helpers

def _get_env(name: str, default: str) -> str:
    val = os.getenv(name)
    return val if val is not None and val.strip() != "" else default


# Base output root for JSONL objects. In production use cloud URIs (e.g., s3://).
OBJECT_BASE_URI = _get_env("OBJECT_BASE_URI", "out://final")  # e.g., "s3://bucket/final"

# Tokenizer for chunk sizing. Align with embedding backend (Sentence-Transformers).
# Use a valid model name
TOKENIZER_NAME = _get_env("TOKENIZER", "hf:bert-base-uncased")

# Summarizer configuration currently handled inside make_summarizer(); keep env for future.
SUMMARIZER_MODEL = _get_env("SUMMARIZER_MODEL", "facebook/bart-large-cnn")

# Chunking defaults (tune to your tokenizer)
CHUNK_TURN_TOKENS = int(_get_env("CHUNK_TURN_TOKENS", "320"))
CHUNK_TURN_OVERLAP = int(_get_env("CHUNK_TURN_OVERLAP", "32"))
CHUNK_TOPIC_MIN = int(_get_env("CHUNK_TOPIC_MIN", "5"))

# Gating limits
MIN_TOKENS = int(_get_env("MIN_TOKENS", "12"))
MAX_DURATION_MS = int(_get_env("MAX_DURATION_MS", "120000"))

# Compression:  "gzip" | "none"
FINAL_COMPRESSION = _get_env("FINAL_COMPRESSION", "zstd").lower()


# Object URI builder

def _object_uri(org_id: str, meeting_id: str, version: int) -> str:
    """
    Build object URI path. For local FS demo, we map:
      out://final/{org}/{meeting}/v{n}/final.jsonl[.zst|.gz]
    """
    suffix = ".jsonl"
    if FINAL_COMPRESSION == "zstd":
        suffix += ".zst"
    elif FINAL_COMPRESSION == "gzip":
        suffix += ".gz"
    # If Azure configured, return Azure URL style
    if os.getenv("AZURE_STORAGE_CONNECTION_STRING") or (os.getenv("AZURE_STORAGE_ACCOUNT") and os.getenv("AZURE_STORAGE_CONTAINER")):
        # Extract account name from connection string or env var
        if os.getenv("AZURE_STORAGE_CONNECTION_STRING"):
            # Parse connection string to get account name
            conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
            account_name = None
            for part in conn_str.split(';'):
                if part.startswith('AccountName='):
                    account_name = part.split('=')[1]
                    break
            if not account_name:
                raise ValueError("Could not extract AccountName from connection string")
        else:
            account_name = os.getenv("AZURE_STORAGE_ACCOUNT")
        
        container = os.getenv("AZURE_STORAGE_CONTAINER", "chunks")
        blob_name = f"meeting-{meeting_id}-v{version}{suffix}"
        return f"https://{account_name}.blob.core.windows.net/{container}/{blob_name}"
    base = OBJECT_BASE_URI.rstrip("/")
    return f"{base}/{org_id}/{meeting_id}/v{version}/final{suffix}"


# Azure client setup (lazy)
_AZURE_BLOB_SERVICE: Optional[BlobServiceClient] = None

def _get_blob_service() -> Optional[BlobServiceClient]:
    global _AZURE_BLOB_SERVICE
    if _AZURE_BLOB_SERVICE is not None:
        return _AZURE_BLOB_SERVICE
    
    try:
        # Try connection string first, then fall back to account/key
        connection_string = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
        if connection_string:
            print(f"Initializing Azure Blob Storage with connection string...")
            _AZURE_BLOB_SERVICE = BlobServiceClient.from_connection_string(connection_string)
            print(f"Azure Blob Storage initialized successfully")
            return _AZURE_BLOB_SERVICE
        
        # Fallback to account/key method
        acct = os.getenv("AZURE_STORAGE_ACCOUNT")
        key = os.getenv("AZURE_STORAGE_KEY")
        if acct and key:
            print(f"Initializing Azure Blob Storage with account/key for account: {acct}")
            _AZURE_BLOB_SERVICE = BlobServiceClient(
                account_url=f"https://{acct}.blob.core.windows.net",
                credential=key,
            )
            print(f"Azure Blob Storage initialized successfully")
            return _AZURE_BLOB_SERVICE
        
        print("Azure Storage credentials not found - will use local storage as fallback")
        return None
    except Exception as e:
        print(f"Failed to initialize Azure Blob Storage: {e}")
        return None
# Ensure RAG default base url points to local 8082 if not provided
if not os.getenv("RAG_BASE_URL"):
    os.environ["RAG_BASE_URL"] = "http://localhost:8082"



# Simple sanitize helpers (local, no external deps)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")

def _sanitize_text(text: str) -> str:
    """Normalize and lightly mask PII before summarization."""
    if not text:
        return text
    # Unicode NFKC
    t = unicodedata.normalize("NFKC", text)
    # Collapse whitespace
    t = re.sub(r"\s+", " ", t).strip()
    # Basic PII masking
    t = _EMAIL_RE.sub("[EMAIL]", t)
    t = _PHONE_RE.sub("[PHONE]", t)
    return t


# Deterministic IDs

def _deterministic_chunk_id(*, meeting_id: str, org_id: str, granularity: str, start_ms: int, end_ms: int, version: int, text_norm: str) -> str:
    """Compute a stable SHA1-based chunk id."""
    h = hashlib.sha1()
    # Use key fields + normalized text hash for stability across re-runs.
    payload = f"{meeting_id}|{org_id}|{granularity}|{start_ms}|{end_ms}|{version}|{hashlib.sha1((text_norm or '').encode('utf-8')).hexdigest()}"
    h.update(payload.encode("utf-8"))
    return f"chk_{h.hexdigest()[:16]}"


# Reconcile hook
def reconcile_meeting_stub(meeting_id: str) -> List[AlignedUtterance]:
    """
    Temporary stub for reconciliation. Replace with real implementation:
      - Load raw transcripts/ocr by meeting_id
      - Align into AlignedUtterance[]
    """
    raise NotImplementedError("reconcile_meeting is not implemented. Provide aligned utterances explicitly.")


# Finalize orchestration
def run_finalize(
    *,
    meeting_id: str,
    org_id: str,
    version: Optional[int] = None,
    aligned: Optional[List[AlignedUtterance]] = None,
    include_topic_blocks: bool = True,
    notify_rag: bool = True,
) -> FinalizeResult:
    """
    End-to-end finalize pipeline:
      1- Reconcile (or use provided `aligned`).
      2- Turn-window chunking (required).
      3- Optional topic-block chunking with summarization (sanitized).
      4- Normalize chunks (incl. PII mask).
      5- Gating (token/duration).
      6- Deterministic IDs + membership relations.
      7- JSONL write + optional RAG notify.
    """
    # 1) Reconcile or use provided aligned utterances
    if aligned is None:
        aligned = reconcile_meeting_stub(meeting_id)

    if not aligned:
        # Empty meeting: still produce an empty file for idempotency
        v = version if version is not None else next_version(meeting_id)
        uri = _object_uri(org_id, meeting_id, v)
        _write_jsonl_lines(uri, [])
        return FinalizeResult(object_uri=uri, count=0, version=v, meeting_id=meeting_id, org_id=org_id, chunks=[])

    # Validate time monotonicity for safety
    pairs = [(u.start_ms, u.end_ms) for u in aligned]
    if not ensure_monotonic_times(pairs):
        aligned = sorted(aligned, key=lambda u: (u.start_ms, u.end_ms))

    # 2) Tokenizer (align target sizing with your embedding model)
    hf_tok = get_tokenizer(TOKENIZER_NAME)

    # 3) Turn-window chunking (required)
    v = version if version is not None else next_version(meeting_id)
    tw_chunks = chunk_turn_window(
        aligned=aligned,
        meeting_id=meeting_id,
        org_id=org_id,
        version=v,
        hf_tokenizer=hf_tok,
        target_tokens=CHUNK_TURN_TOKENS,
        overlap_tokens=CHUNK_TURN_OVERLAP,
    )

    # 4) Optional topic-block chunking + summarization with sanitization
    tb_chunks: List[Chunk] = []
    if include_topic_blocks:
        summarizer = make_summarizer()
        def summarize_sanitized(text: str) -> str:
            return summarizer.summarize(_sanitize_text(text))

        tb_chunks = chunk_topic_block(
            aligned=aligned,
            meeting_id=meeting_id,
            org_id=org_id,
            version=v,
            block_minutes=CHUNK_TOPIC_MIN,
            summarize_fn=summarize_sanitized,
        )

    # Combine
    chunks: List[Chunk] = tw_chunks + tb_chunks

    # 5) Normalization + PII masking on chunk objects
    chunks = normalize_chunks(
        chunks,
        do_nfkc=True,
        do_lower=False,
        do_strip_diacritics=False,
        do_collapse_ws=True,
        apply_pii_mask=True,
        max_chars=4000,
    )

    # 6) Gating by token count and duration
    def _tok_count(txt: str) -> int:
        if not txt:
            return 0
        try:
            return len(hf_tok.tokenize(txt))
        except Exception:
            # Fallback: whitespace token count
            return len(txt.split())

    def _keep(c: Chunk) -> bool:
        dur_ok = (c.end_ms - c.start_ms) <= MAX_DURATION_MS
        basis = c.text_norm or c.text_original or ""
        tok_ok = _tok_count(basis) >= MIN_TOKENS
        # You may add more guards here as needed
        return dur_ok and tok_ok

    chunks = [c for c in chunks if _keep(c)]

    # 7) Deterministic IDs + membership relations
    # Map chunk_id if missing or enforce determinism. Also compute memberships:
    # - Turn-window chunks get parent_block_id (if contained in a topic block)
    # - Topic-block chunks get member_chunk_ids listing included tw chunks
    # We operate during serialization (no mutation required on Chunk dataclass).

    # Partition back for membership calculations
    tw_only = [c for c in chunks if getattr(c, "granularity", "") == "turn_window"]
    tb_only = [c for c in chunks if getattr(c, "granularity", "") == "topic_block"]

    # Precompute deterministic ids for stable use in relations
    def _canonical_id(c: Chunk) -> str:
        txt = c.text_norm or c.text_original or ""
        return _deterministic_chunk_id(
            meeting_id=c.meeting_id,
            org_id=c.org_id,
            granularity=c.granularity,
            start_ms=c.start_ms,
            end_ms=c.end_ms,
            version=c.version,
            text_norm=txt,
        )

    det_id_map: Dict[str, str] = {}
    for c in chunks:
        det_id_map[id(c)] = _canonical_id(c)

    # Membership: for each tw chunk, find the (first) topic block containing it in time
    tb_spans = [(c, c.start_ms, c.end_ms) for c in tb_only]
    parent_by_tw: Dict[str, str] = {}
    members_by_tb: Dict[str, List[str]] = {det_id_map[id(tb)]: [] for tb in tb_only}

    for tw in tw_only:
        tw_id = det_id_map[id(tw)]
        for tb, s, e in tb_spans:
            if tw.start_ms >= s and tw.end_ms <= e:
                tb_id = det_id_map[id(tb)]
                parent_by_tw[tw_id] = tb_id
                members_by_tb[tb_id].append(tw_id)
                break  # assign to first containing block

    # 8) Versioning & JSONL write
    uri, count, checksum = write_jsonl(chunks, org_id, meeting_id, v, det_id_map, parent_by_tw, members_by_tb)

    # 9) Optional: notify RAG backend that finalize is ready
    if notify_rag and RAGNotifier is not None and os.getenv("RAG_BASE_URL"):
        try:
            RAGNotifier().notify_finalize_ready(
                meeting_id=meeting_id,
                org_id=org_id,
                object_uri=uri,
                version=v,
                count=count,
                checksum=checksum,
            )
        except Exception:
            # Do not fail finalize on notifier errors.
            pass

    return FinalizeResult(
        object_uri=uri,
        count=count,
        version=v,
        meeting_id=meeting_id,
        org_id=org_id,
        chunks=chunks,
    )


# Versioning & JSONL serialization
def next_version(meeting_id: str) -> int:
    """
    Simple local version provider:
      - For demo, return 1. Callers should pass explicit version or manage via DB.
    """
    return 1


def write_jsonl(
    chunks: List[Chunk],
    org_id: str,
    meeting_id: str,
    version: int,
    det_id_map: Dict[str, str],
    parent_by_tw: Dict[str, str],
    members_by_tb: Dict[str, List[str]],
) -> Tuple[str, int, str]:
    """
    Serialize chunk list to line-delimited JSON and write via arya_common.storage.
    Includes deterministic ids and membership relations at serialization time.
    Returns (object_uri, count, checksum_sha256).
    """
    uri = _object_uri(org_id, meeting_id, version)

    lines: List[str] = []
    for ch in chunks:
        ch_id = det_id_map[id(ch)]
        parent_block_id: Optional[str] = None
        member_chunk_ids: Optional[List[str]] = None

        if ch.granularity == "turn_window":
            parent_block_id = parent_by_tw.get(ch_id)
        elif ch.granularity == "topic_block":
            member_chunk_ids = members_by_tb.get(ch_id, [])

        # RAG service expects this specific format
        rec: Dict[str, Any] = {
            "meeting_id": ch.meeting_id,
            "source": "fused_final",
            "type": "fusion.aligned.segment",
            "text": ch.text_norm or ch.text_original,  # Required top-level field
            "span": {
                "ts_start_ms": ch.start_ms,
                "ts_end_ms": ch.end_ms
            },
            "payload": {
                "speaker": ch.speaker_name or ch.speaker_id or "Unknown",
                "text": ch.text_norm or ch.text_original,
                "confidence": 0.95,  # Default confidence
                "granularity": ch.granularity,
                "chunk_id": ch_id,
                "chunk_summary": ch.chunk_summary,
                "lang": ch.lang,
                "screen_ids": ch.screen_ids,
            },
            "meta": {
                "org_id": ch.org_id,
                "version": ch.version,
                "parent_block_id": parent_block_id,
                "member_chunk_ids": member_chunk_ids,
                "topic_id": ch.topic_id,
                "text_original": ch.text_original,
            },
            "is_final": True,
            "version": ch.version,
        }
        lines.append(json.dumps(rec, ensure_ascii=False))

    # Compute checksum over the exact bytes we will write (line + "\n")
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    checksum = h.hexdigest()

    # Delegate write
    if uri.startswith("https://") and ".blob.core.windows.net/" in uri:
        # Write to Azure Blob Storage using connection string
        svc = _get_blob_service()
        assert svc is not None
        
        # Parse the Azure URL to get container and blob name
        # https://account.blob.core.windows.net/container/blob
        parts = uri.split("/")
        container = parts[3]  # container name
        blob_name = "/".join(parts[4:])  # blob path
        
        data = "\n".join(lines)
        container_client = svc.get_container_client(container)
        try:
            container_client.create_container()
        except Exception:
            pass
        container_client.upload_blob(name=blob_name, data=data, overwrite=True)
    elif uri.startswith("az://"):
        # Legacy az:// format
        svc = _get_blob_service()
        assert svc is not None
        # az://container/path...
        without_scheme = uri[len("az://"):]
        container, _, blob_name = without_scheme.partition("/")
        data = "\n".join(lines)
        container_client = svc.get_container_client(container)
        try:
            container_client.create_container()
        except Exception:
            pass
        container_client.upload_blob(name=blob_name, data=data, overwrite=True)
    else:
        storage_write_jsonl(uri, lines, compression=FINAL_COMPRESSION)

    return uri, len(chunks), checksum

# Local utility
def _write_jsonl_lines(uri: str, lines: List[str]) -> None:
    storage_write_jsonl(uri, lines, compression=FINAL_COMPRESSION)


def run_finalize_local(
    *,
    meeting_id: str,
    org_id: str,
    version: Optional[int] = None,
    aligned: Optional[List[AlignedUtterance]] = None,
    include_topic_blocks: bool = True,
    notify_rag: bool = True,
) -> FinalizeResult:
    """
    Local version of run_finalize that writes to local filesystem instead of using out:// URIs.
    Used for processing transcript notifications with direct file paths.
    """
    # 1) Reconcile or use provided aligned utterances
    if aligned is None:
        aligned = reconcile_meeting_stub(meeting_id)

    if not aligned:
        # Empty meeting: still produce an empty file for idempotency
        v = version if version is not None else next_version(meeting_id)
        
        # Try Azure Storage first for empty files too
        svc = _get_blob_service()
        if svc is not None:
            try:
                container = os.getenv("AZURE_STORAGE_CONTAINER", "chunks")
                blob_name = f"meeting-{meeting_id}-v{v}.jsonl"
                
                print(f"Creating empty meeting file in Azure Storage: {blob_name}")
                container_client = svc.get_container_client(container)
                
                # Ensure container exists
                try:
                    container_client.create_container()
                except Exception:
                    pass  # Container might already exist
                
                # Upload empty file
                container_client.upload_blob(name=blob_name, data="", overwrite=True)
                
                # Generate Azure URL
                if os.getenv("AZURE_STORAGE_CONNECTION_STRING"):
                    conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
                    account_name = None
                    for part in conn_str.split(';'):
                        if part.startswith('AccountName='):
                            account_name = part.split('=')[1]
                            break
                    if account_name:
                        local_uri = f"https://{account_name}.blob.core.windows.net/{container}/{blob_name}"
                    else:
                        local_uri = f"az://{container}/{blob_name}"
                else:
                    account_name = os.getenv("AZURE_STORAGE_ACCOUNT")
                    local_uri = f"https://{account_name}.blob.core.windows.net/{container}/{blob_name}"
                
                return FinalizeResult(object_uri=local_uri, count=0, version=v, meeting_id=meeting_id, org_id=org_id, chunks=[])
                
            except Exception as e:
                print(f"Failed to create empty file in Azure Storage: {e}")
                print("Falling back to local storage for empty file...")
        
        # Fallback to local storage
        filename = f"meeting-{meeting_id}-v{v}.jsonl"
        chunks_path = Path("chunks").resolve() / filename
        local_uri = str(chunks_path).replace("\\", "/")
        os.makedirs("chunks", exist_ok=True)
        with open(chunks_path, "w", encoding="utf-8") as f:
            pass  # Create empty file
        return FinalizeResult(object_uri=local_uri, count=0, version=v, meeting_id=meeting_id, org_id=org_id, chunks=[])

    # Validate time monotonicity for safety
    pairs = [(u.start_ms, u.end_ms) for u in aligned]
    if not ensure_monotonic_times(pairs):
        aligned = sorted(aligned, key=lambda u: (u.start_ms, u.end_ms))

    # 2) Tokenizer (align target sizing with your embedding model)
    hf_tok = get_tokenizer(TOKENIZER_NAME)

    # 3) Turn-window chunking (required)
    v = version if version is not None else next_version(meeting_id)
    tw_chunks = chunk_turn_window(
        aligned=aligned,
        meeting_id=meeting_id,
        org_id=org_id,
        version=v,
        hf_tokenizer=hf_tok,
        target_tokens=CHUNK_TURN_TOKENS,
        overlap_tokens=CHUNK_TURN_OVERLAP,
    )

    # 4) Optional topic-block chunking + summarization with sanitization
    tb_chunks: List[Chunk] = []
    if include_topic_blocks:
        summarizer = make_summarizer()
        def summarize_sanitized(text: str) -> str:
            return summarizer.summarize(_sanitize_text(text))

        tb_chunks = chunk_topic_block(
            aligned=aligned,
            meeting_id=meeting_id,
            org_id=org_id,
            version=v,
            block_minutes=CHUNK_TOPIC_MIN,
            summarize_fn=summarize_sanitized,
        )

    # Combine
    chunks: List[Chunk] = tw_chunks + tb_chunks

    # 5) Normalization + PII masking on chunk objects
    chunks = normalize_chunks(
        chunks,
        do_nfkc=True,
        do_lower=False,
        do_strip_diacritics=False,
        do_collapse_ws=True,
        apply_pii_mask=True,
        max_chars=4000,
    )

    # 6) Gating by token count and duration
    def _tok_count(txt: str) -> int:
        if not txt:
            return 0
        try:
            return len(hf_tok.tokenize(txt))
        except Exception:
            # Fallback: whitespace token count
            return len(txt.split())

    def _keep(c: Chunk) -> bool:
        dur_ok = (c.end_ms - c.start_ms) <= MAX_DURATION_MS
        basis = c.text_norm or c.text_original or ""
        tok_ok = _tok_count(basis) >= MIN_TOKENS
        # You may add more guards here as needed
        return dur_ok and tok_ok

    chunks = [c for c in chunks if _keep(c)]

    # 7) Deterministic IDs + membership relations
    # Map chunk_id if missing or enforce determinism. Also compute memberships:
    # - Turn-window chunks get parent_block_id (if contained in a topic block)
    # - Topic-block chunks get member_chunk_ids listing included tw chunks
    # We operate during serialization (no mutation required on Chunk dataclass).

    # Partition back for membership calculations
    tw_only = [c for c in chunks if getattr(c, "granularity", "") == "turn_window"]
    tb_only = [c for c in chunks if getattr(c, "granularity", "") == "topic_block"]

    # Precompute deterministic ids for stable use in relations
    def _canonical_id(c: Chunk) -> str:
        txt = c.text_norm or c.text_original or ""
        return _deterministic_chunk_id(
            meeting_id=c.meeting_id,
            org_id=c.org_id,
            granularity=c.granularity,
            start_ms=c.start_ms,
            end_ms=c.end_ms,
            version=c.version,
            text_norm=txt,
        )

    det_id_map: Dict[str, str] = {}
    for c in chunks:
        det_id_map[id(c)] = _canonical_id(c)

    # Membership: for each tw chunk, find the (first) topic block containing it in time
    tb_spans = [(c, c.start_ms, c.end_ms) for c in tb_only]
    parent_by_tw: Dict[str, str] = {}
    members_by_tb: Dict[str, List[str]] = {det_id_map[id(tb)]: [] for tb in tb_only}

    for tw in tw_only:
        tw_id = det_id_map[id(tw)]
        for tb, s, e in tb_spans:
            if tw.start_ms >= s and tw.end_ms <= e:
                tb_id = det_id_map[id(tb)]
                parent_by_tw[tw_id] = tb_id
                members_by_tb[tb_id].append(tw_id)
                break  # assign to first containing block

    # 8) Write to local filesystem
    local_uri, count, checksum = write_jsonl_local(chunks, org_id, meeting_id, v, det_id_map, parent_by_tw, members_by_tb)

    # 9) Optional: notify RAG backend that finalize is ready
    if notify_rag and RAGNotifier is not None and os.getenv("RAG_BASE_URL"):
        try:
            RAGNotifier().notify_finalize_ready(
                meeting_id=meeting_id,
                org_id=org_id,
                object_uri=local_uri,
                version=v,
                count=count,
                checksum=checksum,
            )
        except Exception:
            # Do not fail finalize on notifier errors.
            pass

    return FinalizeResult(
        object_uri=local_uri,
        count=count,
        version=v,
        meeting_id=meeting_id,
        org_id=org_id,
        chunks=chunks,
    )


def write_jsonl_local(
    chunks: List[Chunk],
    org_id: str,
    meeting_id: str,
    version: int,
    det_id_map: Dict[str, str],
    parent_by_tw: Dict[str, str],
    members_by_tb: Dict[str, List[str]],
) -> Tuple[str, int, str]:
    """
    Write chunks to local filesystem as JSONL.
    Returns (file_path, count, checksum_sha256).
    """
    # Create chunks directory
    os.makedirs("chunks", exist_ok=True)
    
    # Local file path - use absolute path for RAG service
    filename = f"meeting-{meeting_id}-v{version}.jsonl"
    chunks_path = Path("chunks").resolve() / filename
    local_uri = str(chunks_path).replace("\\", "/")

    lines: List[str] = []
    for ch in chunks:
        ch_id = det_id_map[id(ch)]
        parent_block_id: Optional[str] = None
        member_chunk_ids: Optional[List[str]] = None

        if ch.granularity == "turn_window":
            parent_block_id = parent_by_tw.get(ch_id)
        elif ch.granularity == "topic_block":
            member_chunk_ids = members_by_tb.get(ch_id, [])

        # RAG service expects this specific format
        rec: Dict[str, Any] = {
            "meeting_id": ch.meeting_id,
            "source": "fused_final",
            "type": "fusion.aligned.segment",
            "text": ch.text_norm or ch.text_original,  # Required top-level field
            "span": {
                "ts_start_ms": ch.start_ms,
                "ts_end_ms": ch.end_ms
            },
            "payload": {
                "speaker": ch.speaker_name or ch.speaker_id or "Unknown",
                "text": ch.text_norm or ch.text_original,
                "confidence": 0.95,  # Default confidence
                "granularity": ch.granularity,
                "chunk_id": ch_id,
                "chunk_summary": ch.chunk_summary,
                "lang": ch.lang,
                "screen_ids": ch.screen_ids,
            },
            "meta": {
                "org_id": ch.org_id,
                "version": ch.version,
                "parent_block_id": parent_block_id,
                "member_chunk_ids": member_chunk_ids,
                "topic_id": ch.topic_id,
                "text_original": ch.text_original,
            },
            "is_final": True,
            "version": ch.version,
        }
        lines.append(json.dumps(rec, ensure_ascii=False))

    # Compute checksum over the exact bytes we will write (line + "\n")
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    checksum = h.hexdigest()

    # Write to Azure Storage if configured, else fallback to local storage
    svc = _get_blob_service()
    if svc is not None:
        try:
            container = os.getenv("AZURE_STORAGE_CONTAINER", "chunks")
            blob_name = f"meeting-{meeting_id}-v{version}.jsonl"
            data = "\n".join(lines)
            
            print(f"Uploading chunks to Azure Storage container '{container}' as '{blob_name}'")
            container_client = svc.get_container_client(container)
            
            # Ensure container exists
            try:
                container_client.create_container()
                print(f"Created Azure Storage container '{container}'")
            except Exception as e:
                # Container might already exist, which is fine
                print(f"Container '{container}' already exists or couldn't be created: {e}")
            
            # Upload the blob
            container_client.upload_blob(name=blob_name, data=data, overwrite=True)
            print(f"Successfully uploaded chunks to Azure Storage: {blob_name}")
            
            # Generate Azure URL
            if os.getenv("AZURE_STORAGE_CONNECTION_STRING"):
                # Extract account name from connection string
                conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
                account_name = None
                for part in conn_str.split(';'):
                    if part.startswith('AccountName='):
                        account_name = part.split('=')[1]
                        break
                if account_name:
                    local_uri = f"https://{account_name}.blob.core.windows.net/{container}/{blob_name}"
                else:
                    local_uri = f"az://{container}/{blob_name}"
            else:
                account_name = os.getenv("AZURE_STORAGE_ACCOUNT")
                local_uri = f"https://{account_name}.blob.core.windows.net/{container}/{blob_name}"
            
            print(f"Azure Storage URI: {local_uri}")
            
        except Exception as e:
            print(f"Failed to upload to Azure Storage: {e}")
            print("Falling back to local storage...")
            # Fallback to local storage
            with open(chunks_path, "w", encoding="utf-8") as f:
                for line in lines:
                    f.write(line + "\n")
            local_uri = str(chunks_path).replace("\\", "/")
    else:
        print("Azure Storage not configured - using local storage")
        with open(chunks_path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(line + "\n")
        local_uri = str(chunks_path).replace("\\", "/")

    return local_uri, len(chunks), checksum

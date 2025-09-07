# Created by Secil Sen
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import json
import httpx

DEFAULT_TIMEOUT = float(os.getenv("RAG_HTTP_TIMEOUT", "30.0"))
RAG_BASE_URL = os.getenv("RAG_BASE_URL", "http://localhost:8081")
RAG_API_KEY = os.getenv("RAG_API_KEY", "")

class RagIndexerError(RuntimeError):
    pass

class RagIndexer:
    """
    Notify RAG backend about a new finalized artifact (manifest).
    RAG backend is responsible for:
      - Reading JSONL from object storage (pull),
      - Computing embeddings (if not precomputed),
      - Upserting dense/sparse indices,
      - Atomically swapping current version for the meeting.
    """

    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None, timeout_s: float = DEFAULT_TIMEOUT) -> None:
        self.base_url = (base_url or RAG_BASE_URL).rstrip("/")
        self.api_key = api_key or RAG_API_KEY
        self.timeout_s = timeout_s

    def _headers(self) -> Dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def notify_manifest(
        self,
        *,
        org_id: str,
        meeting_id: str,
        version: int,
        object_uri: str,
        checksum_sha256: str,
        record_count: int,
        source: str = "fused_final",
        is_final: bool = True,
    ) -> Dict[str, Any]:
        """
        POST /ingest/manifest
        Payload tells RAG where to pull data from and how to version it.
        """
        payload = {
            "org_id": org_id,
            "meeting_id": meeting_id,
            "version": version,
            "object_uri": object_uri,
            "checksum_sha256": checksum_sha256,
            "record_count": record_count,
            "source": source,
            "is_final": is_final,
        }
        url = f"{self.base_url}/ingest/manifest"
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(url, headers=self._headers(), content=json.dumps(payload, ensure_ascii=False))
                resp.raise_for_status()
                return resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"status": "ok"}
        except Exception as e:
            raise RagIndexerError(f"Failed to notify RAG ingest at {url}") from e

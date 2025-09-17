# Created by Secil Sen.
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple, Protocol, Literal, runtime_checkable

# Protocols

@runtime_checkable
class TokenizerFn(Protocol):
    """
    Function contract that converts text to token sequence.
    Should return an ordered token list for the input text.
    Example: HF tokenizer wrapper.
    """
    def __call__(self, text: str) -> List[str]: ...


@runtime_checkable
class SummarizeFn(Protocol):
    """
    Function contract that converts text to a short summary sentence.
    Used in topic-block generation.
    """
    def __call__(self, text: str) -> str: ...


# Reconcile output

@dataclass(frozen=True)
class AlignedUtterance:
    """
    A single conversation unit with aligned time and source, output from the reconcile phase.
    This structure is the direct input to chunking functions.
    """
    meeting_id: str
    speaker_id: str
    speaker_name: Optional[str]
    start_ms: int
    end_ms: int
    text: str
    lang: Optional[str] = None
    asr_conf: Optional[float] = None
    diar_conf: Optional[float] = None
    screen_ids: List[str] = field(default_factory=list)  # OCR/ekran bağlamı

    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


# Chunking types

Granularity = Literal["turn_window", "topic_block", "screen"]

@dataclass
class Chunk:
    """
    Basic piece to be written to RAG. The non-normalized version of the source text
    is stored as 'text_original'; normalization is set in the pipeline.
    """
    chunk_id: str
    meeting_id: str
    org_id: str
    version: int
    granularity: Granularity

    start_ms: int
    end_ms: int

    # Speaker is maintained in turn_window; can be None in topic_block.
    speaker_id: Optional[str]
    speaker_name: Optional[str]

    # text fields
    text_original: str
    text_norm: Optional[str] = None

    # summary and topic fields (for topic_block)
    chunk_summary: Optional[str] = None
    topic_id: Optional[str] = None

    # Contextual fields
    lang: Optional[str] = None
    screen_ids: List[str] = field(default_factory=list)

    # Serialization helper
    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.chunk_id,
            "meeting_id": self.meeting_id,
            "org_id": self.org_id,
            "version": self.version,
            "granularity": self.granularity,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "text_original": self.text_original,
            "text_norm": self.text_norm,
            "chunk_summary": self.chunk_summary,
            "topic_id": self.topic_id,
            "lang": self.lang,
            "screen_ids": list(self.screen_ids),
            "is_final": True,            # finalize hattı için varsayılan
            "source": "fused_final",     # finalize kaynağı
        }


# Manifests & monitoring

IndexStatus = Literal[
    "raw",
    "reconciling",
    "finalized",
    "indexed",
    "superseded",
    "failed",
]

@dataclass(frozen=True)
class FinalChunkManifest:
    """
    Location and summary information of the final JSONL/Parquet output.
    Stored in DB as pointer and control fields.
    """
    org_id: str
    meeting_id: str
    version: int
    object_uri: str              # s3://.../v{n}/final.jsonl.zst
    record_count: int
    checksum_sha256: str
    created_at_iso: str          # ISO8601

    def to_dict(self) -> Dict:
        return {
            "org_id": self.org_id,
            "meeting_id": self.meeting_id,
            "version": self.version,
            "object_uri": self.object_uri,
            "record_count": self.record_count,
            "checksum_sha256": self.checksum_sha256,
            "created_at": self.created_at_iso,
        }


@dataclass(frozen=True)
class MeetingIndexState:
    """
    Meeting-based indexing state machine.
    """
    meeting_id: str
    current_version: Optional[int]
    status: IndexStatus
    updated_at_iso: str
    notes: Optional[str] = None


# Pipeline Helper Types

@dataclass(frozen=True)
class FinalizeResult:
    """
    Summary information of the finalize pipeline output.
    Can be used in API responses.
    """
    object_uri: str
    count: int
    version: int
    meeting_id: str
    org_id: str
    chunks: Optional[List[Chunk]] = None

    def to_dict(self) -> Dict:
        return {
            "object_uri": self.object_uri,
            "count": self.count,
            "version": self.version,
            "meeting_id": self.meeting_id,
            "org_id": self.org_id,
        }

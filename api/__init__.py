from __future__ import annotations

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import json
import re
import asyncio
from pathlib import Path

from pipelines.finalize_pipeline import run_finalize, run_finalize_local
from core.types import AlignedUtterance, FinalizeResult
from pipelines.index_client import RagIndexer


app = FastAPI(title="Fusion Reconcile", version="0.1.0")


class UtteranceIn(BaseModel):
    meeting_id: str
    speaker_id: str
    speaker_name: Optional[str] = None
    start_ms: int
    end_ms: int
    text: str
    lang: Optional[str] = None
    screen_ids: Optional[List[str]] = None


class FinalizeRequest(BaseModel):
    meeting_id: str
    org_id: str
    version: Optional[int] = None
    include_topic_blocks: bool = True
    notify_rag: bool = True
    aligned: Optional[List[UtteranceIn]] = None


class FinalizeResponse(BaseModel):
    object_uri: str
    count: int
    version: int
    meeting_id: str
    org_id: str


class NotifyRequest(BaseModel):
    type: str
    meeting_id: str
    org_id: Optional[str] = "default_org"  # Default fallback
    object_uri: str
    version: int
    count: int
    checksum: str


class NotifyResponse(BaseModel):
    status: str
    message: str
    chunk_uri: Optional[str] = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/finalize", response_model=FinalizeResponse)
def finalize(req: FinalizeRequest):
    try:
        aligned: Optional[List[AlignedUtterance]] = None
        if req.aligned is not None:
            aligned = [
                AlignedUtterance(
                    meeting_id=u.meeting_id,
                    speaker_id=u.speaker_id,
                    speaker_name=u.speaker_name,
                    start_ms=u.start_ms,
                    end_ms=u.end_ms,
                    text=u.text,
                    lang=u.lang,
                    screen_ids=u.screen_ids or [],
                )
                for u in req.aligned
            ]

        res: FinalizeResult = run_finalize(
            meeting_id=req.meeting_id,
            org_id=req.org_id,
            version=req.version,
            aligned=aligned,
            include_topic_blocks=req.include_topic_blocks,
            notify_rag=req.notify_rag,
        )
        return FinalizeResponse(
            object_uri=res.object_uri,
            count=res.count,
            version=res.version,
            meeting_id=res.meeting_id,
            org_id=res.org_id,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _read_jsonl_file(file_path: str) -> List[Any]:
    """Read JSONL or plaintext transcript.

    Heuristics:
    - If any of the first N lines matches "[mm:ss - mm:ss] ...", treat as plaintext transcript; return raw lines.
    - Otherwise, treat as JSONL and parse only lines that look like JSON objects.
    """
    data: List[Any] = []
    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Heuristic: scan more lines to allow headers before first timestamp
    scan_limit = min(len(lines), 100)
    ts_regex = re.compile(r"\[\d{2}:\d{2}\s*-\s*\d{2}:\d{2}\]")
    
    # Check if any line contains timestamp pattern
    found_timestamp = any(ts_regex.search(lines[i].strip() or "") for i in range(scan_limit))
    
    if found_timestamp:
        # Plaintext transcript; return non-empty lines stripped
        return [ln.strip() for ln in lines if ln.strip()]

    # Fallback: parse as JSONL; only attempt json.loads for object-like lines
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("{"):
            try:
                data.append(json.loads(s))
            except Exception:
                # Skip malformed JSON lines silently
                continue
    
    return data


def _convert_to_aligned_utterances(data: List[Dict[str, Any]], meeting_id: str) -> List[AlignedUtterance]:
    """Convert JSONL data to AlignedUtterance objects."""
    utterances = []
    
    # Check if this is the new transcript format (raw text lines)
    if data and isinstance(data[0], str):
        # Parse transcript format: [00:00 - 00:10] spk_0: (line 1) + text (line 2)
        import re
        
        # Pattern for timestamp + speaker on first line: [00:00 - 00:10] spk_0:
        # More flexible pattern to handle spk_0:, spk 0:, spk0: variants and whitespace
        timestamp_pattern = re.compile(r'^\[(\d{2}):(\d{2})\s*-\s*(\d{2}):(\d{2})\]\s*(spk[_ ]?\d+):?\s*$')
        
        i = 0
        while i < len(data):
            line = data[i].strip()
            if not line:
                i += 1
                continue
                
            # Check for timestamp + speaker pattern: [00:00 - 00:10] spk_0:
            match = timestamp_pattern.match(line)
            if match and i + 1 < len(data):
                start_min, start_sec, end_min, end_sec, speaker = match.groups()
                start_ms = (int(start_min) * 60 + int(start_sec)) * 1000
                end_ms = (int(end_min) * 60 + int(end_sec)) * 1000
                
                # Get text from next line
                text_line = data[i + 1].strip()
                if text_line and len(text_line) >= 3:
                    utterances.append(AlignedUtterance(
                        meeting_id=meeting_id,
                        speaker_id=speaker,
                        speaker_name=None,
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=text_line,
                        lang=None,
                        screen_ids=[],
                    ))
                i += 2  # Skip both timestamp and text lines
            else:
                i += 1  # Skip lines that don't match pattern
    
    else:
        # JSONL format with dictionary objects
        for i, item in enumerate(data):
            # Handle different possible field names - prioritize text_corrected, then text_original, text, content
            text = (item.get("text_corrected") or 
                   item.get("text_original") or 
                   item.get("text") or 
                   item.get("content", ""))
            
            speaker_id = (item.get("speaker_id") or 
                         item.get("speaker", ""))
            
            speaker_name = (item.get("speaker_name") or 
                           item.get("speaker_label") or
                           item.get("inferred_speaker"))
            
            # Handle time fields - could be in seconds (start/end) or milliseconds (start_ms/end_ms)
            if "start_ms" in item and "end_ms" in item:
                start_ms = int(item.get("start_ms", 0))
                end_ms = int(item.get("end_ms", start_ms + 1000))
            elif "start" in item and "end" in item:
                # Convert seconds to milliseconds
                start_ms = int(float(item.get("start", 0)) * 1000)
                end_ms = int(float(item.get("end", 0)) * 1000)
            else:
                start_ms = 0
                end_ms = 1000  # Default 1 second
            
            lang = item.get("lang") or item.get("language")
            screen_ids = item.get("screen_ids", []) or item.get("screen_objects", [])
            
            # Skip empty or very short utterances
            if not text or len(text.strip()) < 3:
                continue
                
            utterances.append(AlignedUtterance(
                meeting_id=meeting_id,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text,
                lang=lang,
                screen_ids=screen_ids if isinstance(screen_ids, list) else [],
            ))
    
    return utterances




async def _process_transcript_notification(notify_req: NotifyRequest) -> Dict[str, Any]:
    """Process transcript notification in background."""
    try:
        # Extract file path from object_uri
        if notify_req.object_uri.startswith("file://"):
            file_path = notify_req.object_uri[7:]  # Remove "file://" prefix
        else:
            file_path = notify_req.object_uri
        
        # Read JSONL transcript
        transcript_data = _read_jsonl_file(file_path)
        print(f"Read {len(transcript_data)} lines from transcript")
        
        # Debug: Show what we actually read
        print(f"DEBUG: First few items from transcript:")
        for i, item in enumerate(transcript_data[:5]):
            print(f"  Item {i}: {type(item)} -> '{item}'")
        
        # Convert to AlignedUtterance objects
        aligned_utterances = _convert_to_aligned_utterances(transcript_data, notify_req.meeting_id)
        print(f"Converted to {len(aligned_utterances)} utterances")
        
        print(f"DEBUG: Using org_id='{notify_req.org_id}', meeting_id='{notify_req.meeting_id}'")
        
        # Run finalize pipeline with local output
        result = run_finalize_local(
            meeting_id=notify_req.meeting_id,
            org_id=notify_req.org_id,  # Use actual org_id from notification
            version=notify_req.version,
            aligned=aligned_utterances,
            include_topic_blocks=True,
            notify_rag=True,
        )
        
        # Chunks are already written to local storage by run_finalize_local
        chunk_uri = result.object_uri
        chunk_count = result.count
        
        # Notify RAG service
        try:
            rag_client = RagIndexer()
            rag_response = rag_client.notify_manifest(
                org_id=notify_req.org_id,  # Use actual org_id from notification
                meeting_id=notify_req.meeting_id,
                version=notify_req.version,
                object_uri=chunk_uri,
                checksum=notify_req.checksum,
                count=chunk_count,
            )
            print(f"RAG notification sent: {rag_response}")
        except Exception as e:
            print(f"RAG notification failed: {e}")
        
        return {
            "status": "success",
            "chunk_uri": chunk_uri,
            "chunk_count": chunk_count,
        }
        
    except Exception as e:
        print(f"Error processing transcript: {e}")
        return {
            "status": "error",
            "error": str(e),
        }


@app.post("/meetings/notify", response_model=NotifyResponse)
async def notify_meeting(notify_req: NotifyRequest, background_tasks: BackgroundTasks):
    """Handle transcript notification from transcript service."""
    try:
        # Validate request
        if notify_req.type != "finalize_ready":
            raise HTTPException(status_code=400, detail="Invalid notification type")
        
        # Start background processing
        background_tasks.add_task(_process_transcript_notification, notify_req)
        
        return NotifyResponse(
            status="accepted",
            message="Transcript processing started",
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Created by Secil Sen.
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, Literal

from .types import AlignedUtterance, Chunk, Granularity
from .utils import (
    join_utterances_text,
    compute_span_ms,
    make_chunk_id,
    count_tokens,
)

# Core turn-window chunking

def chunk_turn_window(
    aligned: List[AlignedUtterance],
    *,
    meeting_id: str,
    org_id: str,
    version: int,
    hf_tokenizer,
    target_tokens: int,
    overlap_tokens: int,
    lang: Optional[str] = None,
) -> List[Chunk]:
    """
    Greedy utterance-aware sliding window over aligned utterances.

    Strategy:
    - Grow a window by appending whole utterances until token count >= target_tokens.
    - Emit a chunk with [start_ms, end_ms] covering included utterances.
    - For overlap, backtrack within the just-emitted window to find the earliest
      utterance index 'k' such that tokens(k..j) >= overlap_tokens, then start the
      next window from 'k'. This preserves utterance boundaries while achieving
      token-level overlap approximately.

    Notes:
    - If a *single* utterance already exceeds target_tokens, it becomes its own
      chunk to avoid infinite loops. We do not split inside an utterance.
    - Deterministic: given the same input list and parameters, output ordering and
      chunk_id are stable.
    """
    if not aligned:
        return []
    if target_tokens <= 0:
        raise ValueError("target_tokens must be > 0")
    if not (0 <= overlap_tokens < target_tokens):
        raise ValueError("0 <= overlap_tokens < target_tokens must hold")

    # Pre-compute token lengths per utterance for fast accumulation.
    utt_tokens: List[int] = [
        count_tokens(u.text, hf_tokenizer) for u in aligned
    ]

    chunks: List[Chunk] = []
    n = len(aligned)
    i = 0
    while i < n:
        # Grow window [i..j]
        j = i
        tok_sum = 0
        while j < n and tok_sum < target_tokens:
            tok_sum += utt_tokens[j]
            j += 1
        # Window is now [i..j-1], inclusive.
        # Safety: if a single utterance is larger than target, emit it alone.
        if j == i and n > i:
            j = i + 1
            tok_sum = utt_tokens[i]

        # Build chunk text and timing.
        win_utts = aligned[i:j]
        text_original = join_utterances_text([u.text for u in win_utts])
        start_ms, end_ms = compute_span_ms([u.start_ms for u in win_utts], [u.end_ms for u in win_utts])

        # Speaker fields:
        # - Keep speaker for single-speaker windows, else None (mixed speakers).
        spk_ids = {u.speaker_id for u in win_utts if u.speaker_id}
        speaker_id = next(iter(spk_ids)) if len(spk_ids) == 1 else None
        speaker_name = None
        if speaker_id is not None:
            # Try to fetch the name from the first matching utterance
            for u in win_utts:
                if u.speaker_id == speaker_id:
                    speaker_name = u.speaker_name
                    break

        chunk_id = make_chunk_id(
            meeting_id=meeting_id,
            version=version,
            granularity="turn_window",
            start_ms=start_ms,
            end_ms=end_ms,
            text_original=text_original,
        )

        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                meeting_id=meeting_id,
                org_id=org_id,
                version=version,
                granularity="turn_window",
                start_ms=start_ms,
                end_ms=end_ms,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                text_original=text_original,
                text_norm=None,            # to be filled in normalizer stage
                chunk_summary=None,
                topic_id=None,
                lang=lang or _infer_lang(win_utts),
                screen_ids=_merge_screen_ids(win_utts),
            )
        )

        # Compute next start index 'i' using overlap constraint:
        # Find earliest index k in [i..j) such that tokens(k..j-1) >= overlap_tokens.
        if j >= n:
            break  # last chunk emitted
        if overlap_tokens == 0:
            i = j
            continue

        k = j - 1
        back_acc = 0
        while k > i and back_acc < overlap_tokens:
            back_acc += utt_tokens[k]
            k -= 1
        # If we overshoot too far, correct to within [i..j-1]
        # After loop, tokens(k+1..j-1) >= overlap or k == i
        next_i = max(i, k + 1)
        # Ensure progress (avoid stuck if overlap >= window tokens)
        if next_i >= j:
            next_i = j - 1
        i = max(next_i, i + 1)

    return chunks


# ==============================================================================
# Topic-block chunking (time-based block with summary)
# ==============================================================================

def chunk_topic_block(
    aligned: List[AlignedUtterance],
    *,
    meeting_id: str,
    org_id: str,
    version: int,
    block_minutes: int = 5,
    summarize_fn: Optional[Callable[[str], str]] = None,
    lang: Optional[str] = None,
) -> List[Chunk]:
    """
    Coarse time-based grouping into blocks of approximately `block_minutes`.
    Each block gets:
      - concatenated text,
      - [start_ms, end_ms] span,
      - optional summary via `summarize_fn`,
      - no fixed speaker (speaker_id/name = None), as blocks are multi-speaker by design.
    """
    if not aligned:
        return []
    if block_minutes <= 0:
        raise ValueError("block_minutes must be > 0")

    ms_per_block = block_minutes * 60_000
    blocks: List[List[AlignedUtterance]] = []

    # Partition utterances by cumulative time window.
    block: List[AlignedUtterance] = []
    block_start = aligned[0].start_ms
    for u in aligned:
        # Start a new block if current utterance crosses the time window
        if block and (u.end_ms - block_start) >= ms_per_block:
            blocks.append(block)
            block = []
            block_start = u.start_ms
        block.append(u)
    if block:
        blocks.append(block)

    # Materialize Chunk objects.
    chunks: List[Chunk] = []
    for blk in blocks:
        text_original = join_utterances_text([u.text for u in blk])
        start_ms, end_ms = compute_span_ms([u.start_ms for u in blk], [u.end_ms for u in blk])
        summary = summarize_fn(text_original) if summarize_fn else None

        chunk_id = make_chunk_id(
            meeting_id=meeting_id,
            version=version,
            granularity="topic_block",
            start_ms=start_ms,
            end_ms=end_ms,
            text_original=text_original,
        )
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                meeting_id=meeting_id,
                org_id=org_id,
                version=version,
                granularity="topic_block",
                start_ms=start_ms,
                end_ms=end_ms,
                speaker_id=None,
                speaker_name=None,
                text_original=text_original,
                text_norm=None,
                chunk_summary=summary,
                topic_id=None,            # can be set by a topic segmentation module
                lang=lang or _infer_lang(blk),
                screen_ids=_merge_screen_ids(blk),
            )
        )

    return chunks


# Helpers
def _merge_screen_ids(utts: List[AlignedUtterance]) -> List[str]:
    """Union of screen_ids while preserving a stable order."""
    seen = set()
    out: List[str] = []
    for u in utts:
        for s in u.screen_ids:
            if s not in seen:
                seen.add(s)
                out.append(s)
    return out


def _infer_lang(utts: List[AlignedUtterance]) -> Optional[str]:
    """
    Naive language inference from utterances:
    - return the first non-empty lang if all languages match,
    - otherwise None (mixed).
    """
    langs = [u.lang for u in utts if u.lang]
    if not langs:
        return None
    uniq = set(langs)
    return langs[0] if len(uniq) == 1 else None

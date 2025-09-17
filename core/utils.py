# Created by Secil Sen.
# core/utils.py
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple
from transformers import AutoTokenizer  # type: ignore

# Error classes

class TokenizerError(RuntimeError):
    pass


# HuggingFace tokenizer helpers

def get_tokenizer(name: str):
    """
    Load a HuggingFace tokenizer. Accepts names like
    "bert-base-uncased" or with optional "hf:" prefix.
    """
    model_name = name
    if isinstance(model_name, str) and model_name.startswith("hf:"):
        model_name = model_name[3:]
    return AutoTokenizer.from_pretrained(model_name)  # type: ignore


def tokenize_hf(text: str, hf_tokenizer) -> List[str]:
    """
    Tokenizes text using an HF tokenizer.
    """
    ids = hf_tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    # Return token strings when available; otherwise placeholders per id
    try:
        return hf_tokenizer.convert_ids_to_tokens(ids)
    except Exception:
        return [f"<{i}>" for i in ids]


def count_tokens(text: str, hf_tokenizer) -> int:
    """Returns the number of tokens for the given text using an HF tokenizer."""
    return len(tokenize_hf(text, hf_tokenizer))


def get_token_offsets(
    text: str,
    hf_tokenizer,
) -> Tuple[List[str], Optional[List[Tuple[int, int]]]]:
    """
    Processes text with an HF tokenizer and returns token strings and (if available)
    the offset mapping per token as (char_start, char_end).
    Note: offset_mapping is available for fast tokenizers.
    """
    enc = hf_tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    ids = enc["input_ids"]
    offsets = enc.get("offset_mapping", None)
    tokens = (
        hf_tokenizer.convert_ids_to_tokens(ids)
    )
    return tokens, offsets

# Sliding window helpers

def window_slices(
    tokens: Sequence[str],
    target: int,
    overlap: int,
) -> List[Tuple[int, int]]:
    """
    Produces sliding window index ranges over a token sequence.
    Example: target=320, overlap=32 → [0:320], [288:608], [576:896], ...
    The last window extends to the end of the sequence.
    """
    if target <= 0:
        raise ValueError("target must be > 0")
    if not (0 <= overlap < target):
        raise ValueError("0 <= overlap < target must hold")

    n = len(tokens)
    if n == 0:
        return []

    step = target - overlap
    slices: List[Tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(start + target, n)
        slices.append((start, end))
        if end == n:
            break
        start += step
    return slices


@dataclass(frozen=True)
class TokenWindow:
    start_idx: int
    end_idx: int
    text: str
    token_count: int


def slice_text_by_token_windows_precise(
    text: str,
    hf_tokenizer,
    target: int,
    overlap: int,
) -> List[TokenWindow]:
    """
    Uses offset_mapping from a fast HF tokenizer to extract exact substrings
    for token windows. If offset_mapping is not available, falls back to a
    symbolic representation and only reports token counts.
    """
    tokens, offsets = get_token_offsets(text, hf_tokenizer)
    idx_slices = window_slices(tokens, target, overlap)

    spans: List[TokenWindow] = []
    if offsets is None:
        # Fallback: without exact character offsets, return symbolic content
        for s, e in idx_slices:
            span_text = f"[TOKENS {s}:{e}]"
            spans.append(TokenWindow(start_idx=s, end_idx=e, text=span_text, token_count=(e - s)))
        return spans

    # Exact substring extraction using character offsets
    for s, e in idx_slices:
        if s >= e:
            continue
        char_start = offsets[s][0]
        char_end = offsets[e - 1][1]
        span_text = text[char_start:char_end]
        spans.append(TokenWindow(start_idx=s, end_idx=e, text=span_text, token_count=(e - s)))
    return spans



# Utterance helpers

def normalize_whitespace(s: str) -> str:
    """Collapses multiple whitespaces into a single space and trims edges."""
    return re.sub(r"\s+", " ", s).strip()


def join_utterances_text(utter_texts: Iterable[str]) -> str:
    """Safely concatenates utterance texts."""
    return normalize_whitespace(" ".join(t for t in utter_texts if t))


def compute_span_ms(
    starts_ms: Iterable[int],
    ends_ms: Iterable[int],
) -> Tuple[int, int]:
    """
    Computes the covering [min_start, max_end] span from lists of start and end times.
    Returns (0, 0) if inputs are empty.
    """
    starts = list(starts_ms)
    ends = list(ends_ms)
    if not starts or not ends:
        return 0, 0
    return min(starts), max(ends)


# ID and hashing helpers


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def make_chunk_id(
    meeting_id: str,
    version: int,
    granularity: str,
    start_ms: int,
    end_ms: int,
    text_original: str,
) -> str:
    """
    Deterministic chunk id:
      sha1(meeting_id|version|granularity|start_ms|end_ms|sha256(text_original))
    """
    inner = sha256_hex(text_original)
    payload = f"{meeting_id}|{version}|{granularity}|{start_ms}|{end_ms}|{inner}"
    return sha1_hex(payload)


# Bounds and validation

def clamp(v: int, lo: int, hi: int) -> int:
    """Clamps v into the inclusive range [lo, hi]."""
    return max(lo, min(hi, v))


def ensure_monotonic_times(pairs: Sequence[Tuple[int, int]]) -> bool:
    """
    Verifies that start times are non-decreasing and each pair satisfies start <= end.
    """
    last_start = -1
    for s, e in pairs:
        if s < last_start:
            return False
        if s > e:
            return False
        last_start = s
    return True

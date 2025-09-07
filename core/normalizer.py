# Created by Secil Sen.
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Optional

from .types import Chunk

# Normalization and PII masking helpers

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# International phone patterns (very permissive)
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s\-\.]?)?(?:\(?\d{2,4}\)?[\s\-\.]?)?\d{3,4}[\s\-\.]?\d{3,4}\b")
# IBAN (rough): 2 letters + 2 digits + 11-30 alphanumerics
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b", re.IGNORECASE)
# Credit card (very permissive): 13-19 digits with optional separators
CC_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")

WHITESPACE_RE = re.compile(r"\s+")

def normalize_whitespace(s: str) -> str:
    """Collapse multiple whitespaces and trim edges."""
    return WHITESPACE_RE.sub(" ", s).strip()

def unicode_nfkc(s: str) -> str:
    """Unicode normalization (NFKC) to reduce visually similar variants."""
    return unicodedata.normalize("NFKC", s)

def strip_diacritics(s: str) -> str:
    """Remove accents/diacritics while keeping base letters."""
    nkfd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nkfd if not unicodedata.combining(ch))

def mask_pii(s: str) -> str:
    """
    Replace common PII with placeholders. Keep context while hiding specifics.
    Note: Regexes are intentionally permissive; adjust per compliance requirements.
    """
    s = EMAIL_RE.sub("EMAIL_MASKED", s)
    s = IBAN_RE.sub("IBAN_MASKED", s)
    # Order matters: CC before PHONE helps avoid double-masking long digit runs.
    s = CC_RE.sub("CARD_MASKED", s)
    s = PHONE_RE.sub("PHONE_MASKED", s)
    return s

def normalize_text(
    s: str,
    *,
    do_nfkc: bool = True,
    do_lower: bool = False,
    do_strip_diacritics: bool = False,
    do_collapse_ws: bool = True,
) -> str:
    """
    Text cleaning pipeline used before indexing.
    - NFKC: canonicalizes Unicode
    - lower: makes search more stable for case-insensitive retrieval
    - strip_diacritics: optional accent folding (tr → “ı,ş,ğ” → “i,s,g”)
    - collapse whitespace
    """
    if not s:
        return s
    out = s
    if do_nfkc:
        out = unicode_nfkc(out)
    if do_lower:
        out = out.lower()
    if do_strip_diacritics:
        out = strip_diacritics(out)
    if do_collapse_ws:
        out = normalize_whitespace(out)
    return out

def truncate_len(s: str, max_chars: int) -> str:
    """Hard cap to keep JSONL lines under control."""
    if max_chars and max_chars > 0 and len(s) > max_chars:
        return s[:max_chars]
    return s

# Public API

def normalize_chunks(
    chunks: List[Chunk],
    *,
    do_nfkc: bool = True,
    do_lower: bool = False,
    do_strip_diacritics: bool = False,
    do_collapse_ws: bool = True,
    apply_pii_mask: bool = True,
    max_chars: int = 4000,
) -> List[Chunk]:
    """
    Produce `text_norm` for each chunk while preserving `text_original`.
    Steps:
      - Unicode/whitespace normalization.
      - Optional lowercase and diacritics stripping.
      - PII masking (EMAIL/PHONE/IBAN/CARD).
      - Length cap (safe JSON line size).
    """
    out: List[Chunk] = []
    for ch in chunks:
        t = ch.text_original or ""
        t = normalize_text(
            t,
            do_nfkc=do_nfkc,
            do_lower=do_lower,
            do_strip_diacritics=do_strip_diacritics,
            do_collapse_ws=do_collapse_ws,
        )
        if apply_pii_mask:
            t = mask_pii(t)
        t = truncate_len(t, max_chars=max_chars)

        # Reconstruct an updated Chunk with text_norm set.
        ch.text_norm = t  # type: ignore[attr-defined]
        out.append(ch)
    return out

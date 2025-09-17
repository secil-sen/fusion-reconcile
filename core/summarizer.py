# Created by Secil Sen

from __future__ import annotations
import re
from typing import List, Optional

# Optional dependency: sentence-transformers. Service should run without it.
try:
    from sentence_transformers import SentenceTransformer, util  # type: ignore
except Exception:  # pragma: no cover - optional
    SentenceTransformer = None  # type: ignore
    util = None  # type: ignore

from transformers import pipeline  # for abstractive fallback (BART/T5/Pegasus)


class HybridSummarizer:
    """
    Hybrid summarization:
      - Default: Extractive summary using sentence embeddings (central sentence).
      - Escalation: If text is very long or decision/action signals are detected, use LLM.
    Design goals:
      - Keep fast path cheap and dependency-light.
      - Enable graceful degradation if optional deps are missing.
    """

    def __init__(
        self,
        extractive_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_extractive: bool = True,
        abstractive_model: str = "facebook/bart-large-cnn",
        use_abstractive: bool = True,
        long_chars_threshold: int = 1200,
        decision_signal_keywords: Optional[List[str]] = None,
        abstractive_max_length: int = 72,
        abstractive_min_length: int = 16,
    ) -> None:
        """
        Parameters
        extractive_model:
            Sentence-Transformers model name.
        use_extractive:
            Toggle extractive path. If False or model missing, falls back to simple heuristic.
        abstractive_model:
            HF seq2seq model name for the LLM-based summarization.
        use_abstractive:
            Toggle abstractive path. If False or transformers missing, stays extractive.
        long_chars_threshold:
            If text length exceeds this, prefer abstractive path (when available).
        decision_signal_keywords:
            Extra keywords to detect decision/action signals.
        abstractive_max_length, abstractive_min_length:
            Length constraints for the seq2seq summarizer.
        """
        self.use_extractive = use_extractive and (SentenceTransformer is not None)
        self.use_abstractive = use_abstractive and (pipeline is not None)

        # Load extractive model if available and enabled
        self._emb_model = None
        if self.use_extractive:
            try:
                self._emb_model = SentenceTransformer(extractive_model)
            except Exception:
                self._emb_model = None
                self.use_extractive = False

        # Lazy-load abstractive pipeline on first use (to reduce cold start)
        self._abstractive_pipe = None
        self._abstr_model_name = abstractive_model
        self._abs_max_len = abstractive_max_length
        self._abs_min_len = abstractive_min_length

        self.long_chars_threshold = long_chars_threshold
        self.decision_signal_keywords = (
            decision_signal_keywords
            or [
                # Turkish
                "karar ver", "karar verildi", "aksiyon", "yapılacaklar", "görev", "sorumlu", "deadline",
                "teslim", "hemen", "onayla", "takip", "eylem", "aksiyon maddesi",
                # English
                "decision", "decide", "action item", "owner", "deadline", "due date",
                "follow up", "assign", "approve", "immediately",
            ]
        )

    # Public API
    def summarize(self, text: str) -> str:
        """
        Summarize a topic-block text using hybrid logic.
        Steps:
          - Fast checks and sentence splitting.
          - Decide whether to escalate to abstractive LLM.
          - If escalated and available: abstractive summary.
          - Otherwise: extractive summary (central sentence), or simple fallback.
        """
        cleaned = self._normalize_whitespace(text)
        if not cleaned:
            return ""

        sentences = self._split_sentences(cleaned)
        if len(sentences) == 1:
            # Single sentence: return trimmed snippet
            return sentences[0][:280]

        escalate = self._should_escalate(cleaned, sentences)

        if escalate and self.use_abstractive:
            abs_sum = self._abstractive_summary(cleaned)
            if abs_sum:
                return abs_sum

        if self.use_extractive and self._emb_model is not None and util is not None:
            ext_sum = self._extractive_central_sentence(sentences)
            if ext_sum:
                return ext_sum

        # Final fallback: pick the first informative sentence
        return self._first_nontrivial(sentences)

    # Extractive path

    def _extractive_central_sentence(self, sentences: List[str]) -> Optional[str]:
        """
        Compute sentence embeddings, get centroid, pick the closest sentence to centroid.
        Returns a single-sentence summary.
        """
        try:
            embs = self._emb_model.encode(sentences, convert_to_tensor=True)  # type: ignore
            centroid = embs.mean(dim=0)
            sims = util.cos_sim(embs, centroid)  # type: ignore
            best_idx = int(sims.argmax().item())  # type: ignore
            return sentences[best_idx][:300]
        except Exception:
            return None

    # Abstractive path

    def _abstractive_summary(self, text: str) -> Optional[str]:
        """
        Use a HF seq2seq summarization pipeline
        Truncates overly long inputs gracefully.
        """
        try:
            if self._abstractive_pipe is None:
                self._abstractive_pipe = pipeline(
                    "summarization",
                    model=self._abstr_model_name,
                )
            # Many models have internal max length limits; rely on pipeline truncation.
            out = self._abstractive_pipe(
                text,
                max_length=self._abs_max_len,
                min_length=self._abs_min_len,
                do_sample=False,
            )
            if out and isinstance(out, list) and "summary_text" in out[0]:
                return out[0]["summary_text"].strip()
            return None
        except Exception:
            return None

    # Escalation policy

    def _should_escalate(self, text: str, sentences: List[str]) -> bool:
        """
        Decide whether to escalate to abstractive summarization.
        Conditions:
          - Very long text (char threshold).
          - Decision/action signals detected via keywords or patterns.
        """
        if len(text) >= self.long_chars_threshold:
            return True
        if self._has_decision_action_signal(text, sentences):
            return True
        return False

    def _has_decision_action_signal(self, text: str, sentences: List[str]) -> bool:
        """
        Detect rudimentary decision/action signals.
        Uses:
          - Keyword scan (case-insensitive).
          - Pattern rules for 'assignments' or 'deadlines'.
        """
        lowered = text.lower()
        for kw in self.decision_signal_keywords:
            if kw.lower() in lowered:
                return True

        # Simple assignment/deadline-like patterns
        patterns = [
            r"\b(assign(ed)?|owner|sorumlu)\b",
            r"\b(due|deadline|teslim)\b\s*(on|by|:)?\s*\b(\d{1,2}\s*\w+|\d{4}-\d{2}-\d{2})\b",
            r"\b(hemen|immediately|urgent)\b",
        ]
        for p in patterns:
            if re.search(p, lowered):
                return True
        return False

    # Utilities

    def _first_nontrivial(self, sentences: List[str]) -> str:
        """Return the first informative sentence or the first sentence as fallback."""
        for s in sentences:
            if len(s) > 20 and not self._looks_like_greeting(s):
                return s[:300]
        return sentences[0][:300]

    @staticmethod
    def _looks_like_greeting(s: str) -> bool:
        """Heuristic to skip greetings and empty-signal sentences."""
        s_l = s.lower().strip()
        return bool(re.match(r"^(merhaba|selam|hi|hello|good morning|good afternoon)\b", s_l))

    @staticmethod
    def _normalize_whitespace(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip()

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """
        Lightweight sentence splitter.
        For production, consider a robust segmentation library if needed.
        """
        # Split on punctuation followed by space and capital (basic heuristic)
        # Then post-trim and remove empties.
        parts = re.split(r"(?<=[\.\?\!])\s+(?=[A-ZÇĞİIÖŞÜ])", text)
        out = [p.strip() for p in parts if p and p.strip()]
        # Fallback: if very few splits, try periods only
        if len(out) <= 1:
            out = [s.strip() for s in text.split(".") if s.strip()]
        return out


# Convenience factory used by pipeline code
def make_summarizer() -> HybridSummarizer:
    """
    Returns a default-configured HybridSummarizer.
    Adjust thresholds or models here to centralize config.
    """
    return HybridSummarizer(
        extractive_model="sentence-transformers/all-MiniLM-L6-v2",
        use_extractive=True,
        abstractive_model="facebook/bart-large-cnn",
        use_abstractive=True,
        long_chars_threshold=1200,
        decision_signal_keywords=None,
        abstractive_max_length=72,
        abstractive_min_length=16,
    )

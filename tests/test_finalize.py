from pipelines.finalize_pipeline import run_finalize

'''
res = run_finalize(
    meeting_id="mtg_123",
    org_id="org_abc",
    version=None,              # None ise next_version döner, şu an 1 sabit
    aligned=aligned_utts,      # reconcile sonucu AlignedUtterance listesi
    include_topic_blocks=True,
    notify_rag=False,          # RAG_BASE_URL varsa True da olur
)
print(res.object_uri, res.count, res.version)
'''

# --- TEMP ADAPTER: simple transcript JSON -> aligned utterances ---

import json as _json
from types import SimpleNamespace as _NS
from typing import List as _List, Optional as _Optional

def _temp_aligned_from_full_transcript_json(
    path: str,
    *,
    meeting_id: str,
    org_id: str,
    default_lang: str = "tr"
) -> _List:
    with open(path, "r", encoding="utf-8") as f:
        raw = _json.load(f)

    aligned: _List = []
    for i, item in enumerate(raw):
        text = (item.get("text_corrected") or "").strip()
        if not text:
            continue

        try:
            start_ms = int(round(float(item.get("start", 0.0)) * 1000))
            end_ms = int(round(float(item.get("end", 0.0)) * 1000))
        except Exception:
            continue
        if end_ms < start_ms:
            end_ms = start_ms

        cand = (item.get("candidate_speakers") or [])
        matched_id = None
        matched_name = None
        if cand:
            for c in cand:
                if c.get("matched_speaker_id"):
                    matched_id = c.get("matched_speaker_id")
                    matched_name = c.get("name") or matched_id
                    break
            if matched_id is None and cand[0].get("name"):
                matched_name = cand[0]["name"]
        spk_label = item.get("speaker") or "spk_unknown"

        speaker_id = matched_id or spk_label
        speaker_name = matched_name or spk_label

        aligned.append(
            _NS(
                meeting_id=meeting_id,
                org_id=org_id,
                start_ms=start_ms,
                end_ms=end_ms,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                text_original=text,
                text_norm=None,
                lang=default_lang,
                screen_ids=[],
            )
        )

    aligned.sort(key=lambda u: (u.start_ms, u.end_ms))
    return aligned


def run_finalize_from_transcript(
    *,
    transcript_path: str,
    meeting_id: str,
    org_id: str,
    include_topic_blocks: bool = True,
    notify_rag: bool = False,
    version: _Optional[int] = None,
):
    """
    Basit JSON transkriptten finalize çalıştırır.
    Örnek çağrı:
        run_finalize_from_transcript(
            transcript_path="transcript_V7.json",
            meeting_id="mtg_demo",
            org_id="org_demo",
        )
    """
    aligned = _temp_aligned_from_full_transcript_json(
        transcript_path,
        meeting_id=meeting_id,
        org_id=org_id,
        default_lang="tr",
    )
    return run_finalize(
        meeting_id=meeting_id,
        org_id=org_id,
        version=version,
        aligned=aligned,
        include_topic_blocks=include_topic_blocks,
        notify_rag=notify_rag,
    )

if __name__ == '__main__':
    run_finalize_from_transcript(transcript_path="transcript_V7.json",
                                 meeting_id="meeting01",
                                 org_id="org01",
                                 version="v0.1")

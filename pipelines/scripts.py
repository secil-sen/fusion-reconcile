from __future__ import annotations

import argparse
import json
import sys
from typing import List

from core.types import AlignedUtterance
from pipelines.finalize_pipeline import run_finalize


def _load_aligned(path: str) -> List[AlignedUtterance]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out: List[AlignedUtterance] = []
    for u in data:
        out.append(
            AlignedUtterance(
                meeting_id=u["meeting_id"],
                speaker_id=u.get("speaker_id", ""),
                speaker_name=u.get("speaker_name"),
                start_ms=int(u["start_ms"]),
                end_ms=int(u["end_ms"]),
                text=u.get("text") or u.get("text_original") or "",
                lang=u.get("lang"),
                screen_ids=list(u.get("screen_ids", [])),
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run finalize pipeline from aligned JSON file")
    parser.add_argument("--meeting-id", required=True)
    parser.add_argument("--org-id", required=True)
    parser.add_argument("--aligned-json", required=True, help="Path to JSON array of utterances")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--no-topic", action="store_true", help="Disable topic-block chunks")
    parser.add_argument("--no-notify", action="store_true", help="Disable RAG notify")
    args = parser.parse_args()

    aligned = _load_aligned(args.aligned_json)
    res = run_finalize(
        meeting_id=args.meeting_id,
        org_id=args.org_id,
        version=args.version,
        aligned=aligned,
        include_topic_blocks=(not args.no_topic),
        notify_rag=(not args.no_notify),
    )
    print(json.dumps(res.to_dict(), ensure_ascii=False))


if __name__ == "__main__":
    main()



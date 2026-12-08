"""Validate chatbot/data/app_kb_entries.json schema and safety rules."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REQUIRED_FIELDS = {
    "id", "category", "audience", "question", "question_variants",
    "answer", "tags", "risk", "source_name", "source_url",
    "source_verified", "last_reviewed", "reviewed_by",
}
FORBIDDEN_PATTERNS = [
    (re.compile(r"\byou have\b", re.IGNORECASE), "forbidden 'you have'"),
    (re.compile(r"\bcure\b", re.IGNORECASE), "forbidden 'cure'"),
    (re.compile(r"\bguarantee\b", re.IGNORECASE), "forbidden 'guarantee'"),
    (re.compile(r"\b\d+\s*(?:mg|ml|mcg|g)\b", re.IGNORECASE), "dose pattern"),
    (re.compile(r"https?://", re.IGNORECASE), "unverified URL"),
]


def validate_kb(path: Path | None = None) -> tuple[bool, list[str]]:
    target = path or (Path(__file__).resolve().parent.parent / "chatbot" / "data" / "app_kb_entries.json")
    errors: list[str] = []
    entries = json.loads(target.read_text(encoding="utf-8"))
    seen_ids: set[str] = set()

    for idx, entry in enumerate(entries):
        missing = REQUIRED_FIELDS - set(entry.keys())
        if missing:
            errors.append(f"Entry {idx}: missing fields {sorted(missing)}")
        eid = str(entry.get("id", ""))
        if eid in seen_ids:
            errors.append(f"Duplicate id: {eid}")
        seen_ids.add(eid)

        variants = entry.get("question_variants", [])
        if not (4 <= len(variants) <= 6):
            errors.append(f"{eid}: expected 4-6 question_variants, got {len(variants)}")

        answer = str(entry.get("answer", ""))
        wc = len(answer.split())
        if not (60 <= wc <= 140):
            errors.append(f"{eid}: answer word count {wc} outside 60-140")

        for pat, label in FORBIDDEN_PATTERNS:
            if pat.search(answer) or pat.search(str(entry.get("source_url", ""))):
                errors.append(f"{eid}: contains {label}")

    print(f"Validated {len(entries)} KB entries; errors={len(errors)}")
    for err in errors:
        print("  ERROR:", err)
    return len(errors) == 0, errors


if __name__ == "__main__":
    ok, _ = validate_kb()
    sys.exit(0 if ok else 1)

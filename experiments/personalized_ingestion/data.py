from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SUBJECT_PATTERN = re.compile(r"(subject\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class Episode:
    filename: str
    subject: str
    target: int
    sequence_name: str
    viterbi_sequence: list[str]


def _subject_from_filename(filename: str) -> str:
    match = SUBJECT_PATTERN.search(filename)
    if match is None:
        raise ValueError(f"Não foi possível extrair o sujeito de: {filename}")
    return match.group(1).lower()


def load_episodes(results_json: str | Path, subject: str | None = None) -> list[Episode]:
    """Lê apenas target/windows; ignora ingestion e métricas do detector atual."""
    path = Path(results_json)
    with path.open(encoding="utf-8") as stream:
        document: dict[str, Any] = json.load(stream)

    requested_subject = subject.lower() if subject else None
    episodes = []
    for event in document.get("events", []):
        filename = str(event["filename"])
        event_subject = _subject_from_filename(filename)
        if requested_subject and event_subject != requested_subject:
            continue
        windows = event.get("windows")
        if not isinstance(windows, list) or not windows:
            continue
        episodes.append(
            Episode(
                filename=filename,
                subject=event_subject,
                target=int(event["target"]),
                sequence_name=str(event.get("sequence", "")),
                viterbi_sequence=[str(value) for value in windows],
            )
        )
    if not episodes:
        raise ValueError(f"Nenhum episódio encontrado em {path}.")
    return episodes


"""BIDS dataset tools: bids_describe_dataset, bids_query_recordings, bids_get_participants."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _resolve_bids(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"BIDS root not found: {p}")
    if not p.is_dir():
        raise ValueError(f"BIDS root must be a directory: {p}")
    return p


def bids_describe_dataset(bids_root: str) -> dict[str, Any]:
    """Walk a BIDS dataset root and return a comprehensive structural summary.

    Returns: dataset_name, dataset_description, n_subjects, n_sessions, n_tasks,
             modalities_present, subjects, tasks, total_recordings, total_duration_hours.
    """
    try:
        p = _resolve_bids(bids_root)
        from mcp_physio.io.bids import describe_bids_dataset
        return describe_bids_dataset(p)
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def bids_query_recordings(
    bids_root: str,
    subject: str | None = None,
    session: str | None = None,
    task: str | None = None,
    run: str | None = None,
    modality: str | None = None,
) -> dict[str, Any]:
    """Query a BIDS dataset for recordings matching the given filters.

    Each result includes: subject, session, task, run, modality, file_path,
    sidecar_path, duration_seconds, sample_rate_hz. Supports EEG, ECG, EOG,
    respiration, eye tracking, and motion files in EDF, BDF, FIF, TSV.gz formats.
    """
    try:
        p = _resolve_bids(bids_root)
        from mcp_physio.io.bids import query_bids_recordings
        recordings = query_bids_recordings(p, subject=subject, session=session,
                                           task=task, run=run, modality=modality)
        return {
            "n_recordings": len(recordings),
            "recordings": recordings,
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def bids_get_participants(bids_root: str) -> dict[str, Any]:
    """Return participants.tsv rows and its JSON data dictionary.

    Exposes demographics, group labels, ASRS scores, digit-span scores, and
    any other participant-level metadata the dataset provides.
    """
    try:
        p = _resolve_bids(bids_root)
        from mcp_physio.io.bids import get_bids_participants
        return get_bids_participants(p)
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}

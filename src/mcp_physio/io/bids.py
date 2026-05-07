"""BIDS dataset wrappers using pybids and mne-bids."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def is_bids_root(path: Path) -> bool:
    """Check whether a directory looks like a BIDS dataset root."""
    return (path / "dataset_description.json").exists() or (path / "participants.tsv").exists()


def load_bids_layout(bids_root: Path) -> Any:
    """Load a BIDSLayout (pybids), with graceful degradation."""
    try:
        from bids import BIDSLayout  # type: ignore[import]
        return BIDSLayout(str(bids_root), validate=False)
    except Exception:
        return None


def describe_bids_dataset(bids_root: Path) -> dict[str, Any]:
    """Parse BIDS dataset_description.json and participants.tsv for a summary."""
    desc: dict[str, Any] = {}

    desc_file = bids_root / "dataset_description.json"
    if desc_file.exists():
        with open(desc_file) as fh:
            desc.update(json.load(fh))

    participants_tsv = bids_root / "participants.tsv"
    subjects: list[str] = []
    if participants_tsv.exists():
        df = pd.read_csv(str(participants_tsv), sep="\t")
        if "participant_id" in df.columns:
            subjects = df["participant_id"].tolist()
        else:
            subjects = df.iloc[:, 0].tolist()

    # Count sessions, tasks by directory scanning
    sessions: set[str] = set()
    tasks: set[str] = set()
    n_recordings = 0

    for sub_dir in sorted(bids_root.glob("sub-*")):
        for ses_dir in sub_dir.glob("ses-*"):
            sessions.add(ses_dir.name.replace("ses-", ""))
        for data_dir in sub_dir.rglob("*"):
            if data_dir.is_file():
                name = data_dir.name
                # Extract task from filename
                for part in name.split("_"):
                    if part.startswith("task-"):
                        tasks.add(part.replace("task-", ""))
                # Detect modality from suffix
                for ext in [".edf", ".bdf", ".fif", ".tsv.gz", ".tsv"]:
                    if name.endswith(ext):
                        n_recordings += 1

    layout = load_bids_layout(bids_root)
    if layout is not None:
        try:
            subjects = subjects or layout.get_subjects()
            for s in layout.get_sessions():
                sessions.add(s)
            for t in layout.get_tasks():
                tasks.add(t)
        except Exception:
            pass

    return {
        "dataset_name": desc.get("Name", bids_root.name),
        "dataset_description": desc.get("Description", ""),
        "bids_version": desc.get("BIDSVersion", "unknown"),
        "n_subjects": len(subjects),
        "n_sessions": len(sessions),
        "n_tasks": len(tasks),
        "subjects": subjects,
        "sessions": sorted(sessions),
        "tasks": sorted(tasks),
        "total_recordings": n_recordings,
        "dataset_root": str(bids_root),
    }


def query_bids_recordings(
    bids_root: Path,
    subject: str | None = None,
    session: str | None = None,
    task: str | None = None,
    run: str | None = None,
    modality: str | None = None,
) -> list[dict[str, Any]]:
    """Query BIDS recordings matching the given filters."""
    # Try pybids first
    layout = load_bids_layout(bids_root)
    if layout is not None:
        return _query_via_pybids(layout, bids_root, subject, session, task, run, modality)
    return _query_via_glob(bids_root, subject, session, task, run, modality)


def _query_via_pybids(
    layout: Any,
    bids_root: Path,
    subject: str | None,
    session: str | None,
    task: str | None,
    run: str | None,
    modality: str | None,
) -> list[dict[str, Any]]:
    """Query recordings via pybids BIDSLayout."""
    filters: dict[str, str] = {}
    if subject:
        filters["subject"] = subject.lstrip("sub-")
    if session:
        filters["session"] = session.lstrip("ses-")
    if task:
        filters["task"] = task
    if run:
        filters["run"] = run

    extensions = [".edf", ".bdf", ".fif", ".tsv.gz"]
    try:
        files = layout.get(extension=extensions, **filters)
    except Exception:
        files = []

    recordings = []
    for f in files:
        ents = f.entities
        rec: dict[str, Any] = {
            "subject": ents.get("subject", ""),
            "session": ents.get("session", ""),
            "task": ents.get("task", ""),
            "run": ents.get("run", ""),
            "modality": ents.get("datatype", ents.get("suffix", "")),
            "file_path": f.path,
            "sidecar_path": None,
            "duration_seconds": None,
            "sample_rate_hz": None,
        }
        # Try to get sidecar
        try:
            meta = f.get_metadata()
            rec["sample_rate_hz"] = meta.get("SamplingFrequency")
        except Exception:
            pass
        if modality and modality.lower() not in rec["modality"].lower():
            continue
        recordings.append(rec)
    return recordings


def _query_via_glob(
    bids_root: Path,
    subject: str | None,
    session: str | None,
    task: str | None,
    run: str | None,
    modality: str | None,
) -> list[dict[str, Any]]:
    """Fallback: glob-based BIDS recording discovery."""
    sub_pattern = f"sub-{subject}" if subject else "sub-*"
    recordings = []

    for f in sorted(bids_root.rglob(f"{sub_pattern}*")):
        if not f.is_file():
            continue
        if not any(str(f).endswith(ext) for ext in [".edf", ".bdf", ".fif", ".tsv.gz"]):
            continue
        parts = f.name.split("_")
        ents: dict[str, str] = {}
        for part in parts:
            if "-" in part:
                k, v = part.split("-", 1)
                ents[k] = v

        if session and ents.get("ses") != session.lstrip("ses-"):
            continue
        if task and ents.get("task") != task:
            continue
        if run and ents.get("run") != run:
            continue
        if modality and modality.lower() not in f.name.lower():
            continue

        rec: dict[str, Any] = {
            "subject": ents.get("sub", ""),
            "session": ents.get("ses", ""),
            "task": ents.get("task", ""),
            "run": ents.get("run", ""),
            "modality": ents.get("suffix", _guess_modality_from_path(f)),
            "file_path": str(f),
            "sidecar_path": None,
            "duration_seconds": None,
            "sample_rate_hz": None,
        }
        recordings.append(rec)
    return recordings


def _guess_modality_from_path(path: Path) -> str:
    """Guess modality from file path/name heuristics."""
    name = path.name.lower()
    for mod in ["eeg", "ecg", "eog", "emg", "resp", "eyetrack", "motion", "physio"]:
        if mod in name:
            return mod
    return "unknown"


def get_bids_participants(bids_root: Path) -> dict[str, Any]:
    """Load participants.tsv and its JSON data dictionary."""
    participants_tsv = bids_root / "participants.tsv"
    participants_json = bids_root / "participants.json"

    if not participants_tsv.exists():
        raise FileNotFoundError(f"participants.tsv not found in {bids_root}")

    df = pd.read_csv(str(participants_tsv), sep="\t")
    data_dict: dict[str, Any] = {}
    if participants_json.exists():
        with open(participants_json) as fh:
            data_dict = json.load(fh)

    return {
        "n_participants": len(df),
        "columns": list(df.columns),
        "participants": df.to_dict(orient="records"),
        "data_dictionary": data_dict,
    }

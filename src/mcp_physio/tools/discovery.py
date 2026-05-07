"""Discovery & metadata tools: describe_file, list_channels, read_header, read_annotations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mcp_physio.modality import infer_modality_from_label


def _resolve(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")
    return p


def _detect_format(path: Path) -> str:
    """Auto-detect file format from extension and magic bytes."""
    suffix = path.suffix.lower()
    suffix2 = "".join(path.suffixes[-2:]).lower()
    if path.is_dir():
        if (path / "dataset_description.json").exists() or (path / "participants.tsv").exists():
            return "BIDS-root"
        return "directory"
    if suffix == ".bdf":
        return "BDF"
    if suffix == ".fif":
        return "FIF"
    if suffix2 == ".tsv.gz" or suffix == ".tsv":
        return "TSV"
    if suffix in (".edf",):
        # Distinguish EDF vs EDF+
        from mcp_physio.io.edf import detect_edf_variant
        return detect_edf_variant(path)
    return "unknown"


def describe_file(path: str) -> dict[str, Any]:
    """Auto-detect format and return a high-level summary of a physiological data file.

    This is the primary entry point for agents exploring a new file. Supports
    EDF, EDF+, EDF+D, BDF, FIF, BIDS TSV timeseries, and BIDS dataset roots.

    Returns: format, modalities_detected, n_channels, duration_seconds,
             sample_rates, start_datetime, summary.
    """
    try:
        p = _resolve(path)
        fmt = _detect_format(p)

        if fmt == "BIDS-root":
            from mcp_physio.io.bids import describe_bids_dataset
            info = describe_bids_dataset(p)
            return {
                "format": "BIDS-root",
                "modalities_detected": info.get("modalities_present", []),
                "n_channels": None,
                "duration_seconds": None,
                "sample_rates": [],
                "start_datetime": None,
                "summary": (
                    f"BIDS dataset '{info['dataset_name']}' with {info['n_subjects']} subjects, "
                    f"{info['n_sessions']} sessions, {info['n_tasks']} tasks, "
                    f"{info['total_recordings']} recordings."
                ),
                **info,
            }

        if fmt in ("EDF", "EDF+C", "EDF+D", "BDF", "BDF+D"):
            from mcp_physio.io.edf import read_edf_header
            hdr = read_edf_header(p)
            modalities = list({
                infer_modality_from_label(ch["label"])
                for ch in hdr["channels"]
            })
            sample_rates = list({ch["sample_rate_hz"] for ch in hdr["channels"]})
            return {
                "format": fmt,
                "modalities_detected": modalities,
                "n_channels": hdr["n_channels"],
                "duration_seconds": hdr["duration_seconds"],
                "sample_rates": sample_rates,
                "start_datetime": hdr["start_datetime"],
                "summary": (
                    f"{fmt} file with {hdr['n_channels']} channels, "
                    f"{hdr['duration_seconds']:.1f}s duration. "
                    f"Modalities: {', '.join(modalities)}."
                ),
            }

        if fmt == "FIF":
            from mcp_physio.io.fif import read_fif_header
            hdr = read_fif_header(p)
            modalities = list({
                infer_modality_from_label(ch["label"])
                for ch in hdr["channels"]
            })
            return {
                "format": "FIF",
                "modalities_detected": modalities,
                "n_channels": hdr["n_channels"],
                "duration_seconds": hdr["duration_seconds"],
                "sample_rates": [hdr["sample_rate_hz"]],
                "start_datetime": hdr["start_datetime"],
                "summary": (
                    f"FIF file with {hdr['n_channels']} channels, "
                    f"{hdr['duration_seconds']:.1f}s duration."
                ),
            }

        if fmt == "TSV":
            import pandas as pd
            df = pd.read_csv(str(p), sep="\t", nrows=5)
            return {
                "format": "TSV",
                "modalities_detected": [],
                "n_channels": len(df.columns),
                "duration_seconds": None,
                "sample_rates": [],
                "start_datetime": None,
                "columns": list(df.columns),
                "summary": f"TSV with {len(df.columns)} columns: {list(df.columns)[:10]}",
            }

        return {
            "format": fmt,
            "modalities_detected": [],
            "n_channels": None,
            "duration_seconds": None,
            "sample_rates": [],
            "start_datetime": None,
            "summary": f"Unknown or unsupported format: {p.suffix}",
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def list_channels(path: str) -> dict[str, Any]:
    """Return per-channel metadata for an EDF/EDF+/BDF/FIF file.

    Each channel entry includes: label, inferred_modality, unit, sample_rate_hz,
    physical_range, prefilter, transducer. Modality is inferred from channel
    label heuristics (e.g. Cz -> EEG, ECG -> ECG, HEOG -> EOG, Resp -> resp).
    """
    try:
        p = _resolve(path)
        fmt = _detect_format(p)
        channels: list[dict[str, Any]] = []

        if fmt in ("EDF", "EDF+C", "EDF+D", "BDF", "BDF+D"):
            from mcp_physio.io.edf import read_edf_header
            hdr = read_edf_header(p)
            for ch in hdr["channels"]:
                channels.append({
                    "label": ch["label"],
                    "inferred_modality": infer_modality_from_label(ch["label"]),
                    "unit": ch["unit"],
                    "sample_rate_hz": ch["sample_rate_hz"],
                    "physical_range": [ch["physical_min"], ch["physical_max"]],
                    "prefilter": ch["prefilter"],
                    "transducer": ch["transducer"],
                })
        elif fmt == "FIF":
            from mcp_physio.io.fif import read_fif_header
            hdr = read_fif_header(p)
            for ch in hdr["channels"]:
                channels.append({
                    "label": ch["label"],
                    "inferred_modality": infer_modality_from_label(ch["label"]),
                    "unit": ch.get("unit", ""),
                    "sample_rate_hz": ch.get("sample_rate_hz"),
                    "physical_range": None,
                    "prefilter": None,
                    "transducer": None,
                })
        elif fmt == "TSV":
            import pandas as pd
            df = pd.read_csv(str(p), sep="\t", nrows=0)
            for col in df.columns:
                channels.append({
                    "label": col,
                    "inferred_modality": infer_modality_from_label(col),
                    "unit": None,
                    "sample_rate_hz": None,
                    "physical_range": None,
                    "prefilter": None,
                    "transducer": None,
                })
        else:
            return {"error": f"Format '{fmt}' not supported for channel listing.", "error_type": "ValueError"}

        modality_heuristic = (
            "Labels matched against patterns: EEG electrode names (10-20/10-5 system), "
            "ECG/EKG, EOG/HEOG/VEOG, EMG, Resp/Respiration, PPG/Pleth, gaze/pupil/blink."
        )
        return {
            "n_channels": len(channels),
            "channels": channels,
            "modality_heuristic": modality_heuristic,
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def read_header(path: str) -> dict[str, Any]:
    """Read and return the full file header for EDF/EDF+/BDF/FIF files.

    Includes patient info, recording info, channel metadata, EDF+D discontinuity
    handling, BDF 24-bit support, and unicode-safe decoding.
    """
    try:
        p = _resolve(path)
        fmt = _detect_format(p)
        if fmt in ("EDF", "EDF+C", "EDF+D", "BDF", "BDF+D"):
            from mcp_physio.io.edf import read_edf_header
            return read_edf_header(p)
        if fmt == "FIF":
            from mcp_physio.io.fif import read_fif_header
            return read_fif_header(p)
        return {"error": f"Header reading not supported for format: {fmt}", "error_type": "ValueError"}
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def read_annotations(path: str) -> dict[str, Any]:
    """Read event/annotation data from EDF+ annotations and/or BIDS events.tsv.

    Returns events with onset_seconds, duration_seconds, description, value, source.
    Covers sleep stages, stimulus markers, R-peaks, blinks when present.
    """
    try:
        p = _resolve(path)
        events: list[dict[str, Any]] = []

        # EDF/BDF annotations
        fmt = _detect_format(p)
        if fmt in ("EDF+C", "EDF+D", "BDF", "BDF+D"):
            from mcp_physio.io.edf import read_edf_annotations
            edf_events = read_edf_annotations(p)
            events.extend(edf_events)

        # BIDS events.tsv (same directory or explicit)
        bids_events = _find_bids_events(p)
        if bids_events:
            import pandas as pd
            df = pd.read_csv(str(bids_events), sep="\t")
            for _, row in df.iterrows():
                ev: dict[str, Any] = {
                    "onset_seconds": float(row.get("onset", 0)),
                    "duration_seconds": float(row["duration"]) if "duration" in row and not pd.isna(row["duration"]) else None,
                    "description": str(row.get("trial_type", row.get("stim_type", ""))),
                    "value": str(row.get("value", "")),
                    "source": "bids_events_tsv",
                }
                events.append(ev)

        # Plain TSV as events
        if not events and fmt == "TSV" and "event" in p.name.lower():
            import pandas as pd
            df = pd.read_csv(str(p), sep="\t")
            for _, row in df.iterrows():
                events.append({
                    "onset_seconds": float(row.get("onset", 0)),
                    "duration_seconds": float(row["duration"]) if "duration" in row else None,
                    "description": str(row.get("trial_type", row.get("description", ""))),
                    "value": str(row.get("value", "")),
                    "source": "tsv",
                })

        return {
            "n_events": len(events),
            "events": events,
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _find_bids_events(path: Path) -> Path | None:
    """Look for a BIDS events.tsv adjacent to the given file."""
    if path.is_dir():
        return None
    # Strip last suffix chunk (e.g., _eeg.edf -> _events.tsv)
    stem = path.name
    for suffix in ["_eeg", "_ecg", "_eog", "_emg", "_resp", "_physio", "_eyetrack", "_motion", "_ieeg"]:
        if suffix in stem:
            base = stem.split(suffix)[0]
            candidate = path.parent / f"{base}_events.tsv"
            if candidate.exists():
                return candidate
    # Fallback: look for any *_events.tsv in same directory
    for candidate in sorted(path.parent.glob("*_events.tsv")):
        return candidate
    return None

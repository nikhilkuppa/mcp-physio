"""EDF / EDF+ / BDF reading via pyedflib and MNE."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyedflib


def detect_edf_variant(path: Path) -> str:
    """Detect EDF variant: 'EDF', 'EDF+C', 'EDF+D', 'BDF', 'BDF+'."""
    with open(path, "rb") as f:
        header_bytes = f.read(256)
    version = header_bytes[:8].decode("ascii", errors="replace").strip()
    if version == "\xff" * 8 or path.suffix.lower() == ".bdf":
        # BDF uses 0xFF as version byte
        reserved = header_bytes[192:236].decode("ascii", errors="replace").strip()
        if "EDF+D" in reserved:
            return "BDF+D"
        if "EDF+C" in reserved:
            return "BDF+C"
        return "BDF"
    reserved = header_bytes[192:236].decode("ascii", errors="replace").strip()
    if "EDF+D" in reserved:
        return "EDF+D"
    if "EDF+C" in reserved or "EDF+" in reserved:
        return "EDF+C"
    return "EDF"


def read_edf_header(path: Path) -> dict[str, Any]:
    """Read full EDF/EDF+/BDF header and return as a dict."""
    f = pyedflib.EdfReader(str(path))
    try:
        n_channels = f.signals_in_file
        header: dict[str, Any] = {
            "format": detect_edf_variant(path),
            "n_channels": n_channels,
            "duration_seconds": f.file_duration,
            "start_datetime": str(f.getStartdatetime()),
            "patient_info": {
                "patient_id": _safe_decode(f.getPatientCode()),
                "patient_name": _safe_decode(f.getPatientName()),
                "gender": _safe_decode(f.getGender()),
                "birthdate": _safe_decode(str(f.getBirthdate())),
                "additional": _safe_decode(f.getPatientAdditional()),
            },
            "recording_info": {
                "admin_code": _safe_decode(f.getAdmincode()),
                "technician": _safe_decode(f.getTechnician()),
                "equipment": _safe_decode(f.getEquipment()),
                "recording_additional": _safe_decode(f.getRecordingAdditional()),
            },
            "n_data_records": f.datarecords_in_file,
            "data_record_duration": f.datarecord_duration,
        }
        channels = []
        for i in range(n_channels):
            channels.append({
                "index": i,
                "label": _safe_decode(f.getLabel(i)),
                "unit": _safe_decode(f.getPhysicalDimension(i)),
                "sample_rate_hz": f.getSampleFrequency(i),
                "physical_min": f.getPhysicalMinimum(i),
                "physical_max": f.getPhysicalMaximum(i),
                "digital_min": f.getDigitalMinimum(i),
                "digital_max": f.getDigitalMaximum(i),
                "prefilter": _safe_decode(f.getPrefilter(i)),
                "transducer": _safe_decode(f.getTransducer(i)),
            })
        header["channels"] = channels
        return header
    finally:
        f.close()


def read_edf_annotations(path: Path) -> list[dict[str, Any]]:
    """Read EDF+ annotations from a file."""
    f = pyedflib.EdfReader(str(path))
    try:
        annotations = f.readAnnotations()
        events = []
        for onset, duration, description in zip(*annotations):
            events.append({
                "onset_seconds": float(onset),
                "duration_seconds": float(duration) if duration != "" else None,
                "description": _safe_decode(str(description)),
                "source": "edf_annotation",
            })
        return events
    finally:
        f.close()


def read_edf_signal(
    path: Path,
    channel_label: str,
    start_time: float = 0.0,
    duration: float | None = None,
) -> tuple[np.ndarray, float]:
    """Read a single channel signal from EDF/BDF.

    Returns (signal_array, sample_rate_hz).
    """
    f = pyedflib.EdfReader(str(path))
    try:
        n_channels = f.signals_in_file
        channel_idx = None
        for i in range(n_channels):
            if _safe_decode(f.getLabel(i)).strip().lower() == channel_label.strip().lower():
                channel_idx = i
                break
        if channel_idx is None:
            raise ValueError(f"Channel '{channel_label}' not found in {path}. "
                             f"Available: {[_safe_decode(f.getLabel(i)) for i in range(n_channels)]}")

        sfreq = f.getSampleFrequency(channel_idx)
        total_samples = f.getNSamples()[channel_idx]
        start_sample = int(start_time * sfreq)
        if duration is not None:
            n_samples = int(duration * sfreq)
        else:
            n_samples = total_samples - start_sample

        signal = f.readSignal(channel_idx, start=start_sample, n=n_samples, digital=False)
        return signal, float(sfreq)
    finally:
        f.close()


def _safe_decode(s: Any) -> str:
    """Safely decode bytes or str to a clean string."""
    if isinstance(s, bytes):
        return s.decode("utf-8", errors="replace").strip()
    return str(s).strip() if s is not None else ""

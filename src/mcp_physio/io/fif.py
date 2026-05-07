"""FIF file reading via MNE."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mne
import numpy as np


def read_fif_header(path: Path) -> dict[str, Any]:
    """Read FIF file header metadata."""
    raw = mne.io.read_raw_fif(str(path), preload=False, verbose=False)
    info = raw.info
    channels = []
    for i, ch in enumerate(info["chs"]):
        ch_type = mne.channel_type(info, i)
        channels.append({
            "index": i,
            "label": info["ch_names"][i],
            "type": ch_type,
            "unit": _ch_unit(ch["unit"]),
            "sample_rate_hz": info["sfreq"],
        })

    return {
        "format": "FIF",
        "n_channels": len(info["ch_names"]),
        "duration_seconds": raw.times[-1] if len(raw.times) > 0 else 0.0,
        "sample_rate_hz": info["sfreq"],
        "start_datetime": str(info.get("meas_date", "unknown")),
        "subject_info": info.get("subject_info", {}),
        "channels": channels,
        "meas_id": str(info.get("meas_id", "")),
    }


def read_fif_signal(
    path: Path,
    channel_label: str,
    start_time: float = 0.0,
    duration: float | None = None,
) -> tuple[np.ndarray, float]:
    """Read a single channel from a FIF file.

    Returns (signal_array, sample_rate_hz).
    """
    raw = mne.io.read_raw_fif(str(path), preload=False, verbose=False)
    if channel_label not in raw.ch_names:
        raise ValueError(f"Channel '{channel_label}' not found. Available: {raw.ch_names}")
    tmin = start_time
    tmax = start_time + duration if duration is not None else raw.times[-1]
    raw_crop = raw.copy().crop(tmin=tmin, tmax=tmax)
    raw_crop.load_data()
    idx = raw_crop.ch_names.index(channel_label)
    signal = raw_crop.get_data(picks=[idx])[0]
    return signal, float(raw.info["sfreq"])


def _ch_unit(unit_code: int) -> str:
    """Map MNE unit code to human-readable string."""
    unit_map = {
        107: "V",
        112: "T",
        201: "T/m",
        202: "Am",
        101: "m",
        105: "rad",
        0: "none",
    }
    return unit_map.get(unit_code, str(unit_code))

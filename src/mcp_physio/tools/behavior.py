"""Behavioral signal tools: eyetrack_summary, headmotion_summary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _resolve(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    return p


def eyetrack_summary(
    path: str,
    start_time: float = 0.0,
    duration: float | None = None,
) -> dict[str, Any]:
    """Summarize eye tracking data from BIDS eyetrack TSV or EOG channels in EDF.

    Returns: mean_pupil_size, pupil_variability, n_blinks, blink_rate_per_min,
    n_saccades, saccade_rate_per_min, mean_saccade_amplitude, n_fixations,
    fixation_rate_per_min, mean_fixation_duration, gaze_dispersion.

    Prefers pre-derived blink/saccade/fixation columns when present (as in BBBD),
    falls back to detecting from raw gaze signals.
    """
    try:
        p = _resolve(path)
        suffix = p.suffix.lower()
        suffix2 = "".join(p.suffixes[-2:]).lower()

        # TSV-based eye tracking (BIDS eyetrack.tsv.gz or similar)
        if suffix2 == ".tsv.gz" or suffix == ".tsv":
            return _eyetrack_from_tsv(p, start_time, duration)

        # EDF with EOG channels
        if suffix in (".edf", ".bdf"):
            return _eyetrack_from_edf(p, start_time, duration)

        return {"error": f"Unsupported format for eye tracking: {p.suffix}", "error_type": "ValueError"}
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _eyetrack_from_tsv(p: Path, start_time: float, duration: float | None) -> dict[str, Any]:
    from mcp_physio.io.tsv import read_bids_physio_tsv

    df, sidecar = read_bids_physio_tsv(p, start_time, duration)
    cols = [c.lower() for c in df.columns]
    col_map = {c.lower(): c for c in df.columns}

    sfreq = float(sidecar.get("SamplingFrequency", 1.0))
    total_seconds = len(df) / sfreq if sfreq > 0 else 1.0

    result: dict[str, Any] = {}

    # Pupil size
    for cname in ["pupil_left", "pupil_right", "pupil", "pupil_size", "left_pupil", "right_pupil"]:
        if cname in cols:
            arr = df[col_map[cname]].to_numpy(dtype=float)
            arr = arr[~np.isnan(arr)]
            if len(arr) > 0:
                result["mean_pupil_size"] = float(np.mean(arr))
                result["pupil_variability"] = float(np.std(arr))
                break

    # Blinks — prefer pre-labeled column
    n_blinks = 0
    for cname in ["blink", "blinks", "is_blink", "blink_onset", "blink_id"]:
        if cname in cols:
            arr = df[col_map[cname]].fillna(0).to_numpy()
            # Count transitions (onset of blink)
            transitions = np.diff((arr > 0).astype(int))
            n_blinks = int(np.sum(transitions > 0))
            break

    result["n_blinks"] = n_blinks
    result["blink_rate_per_min"] = round(n_blinks / total_seconds * 60, 2) if total_seconds > 0 else None

    # Saccades
    n_saccades = 0
    saccade_amplitudes: list[float] = []
    for cname in ["saccade", "saccades", "is_saccade", "saccade_amplitude"]:
        if cname in cols:
            arr = df[col_map[cname]].fillna(0).to_numpy()
            if "amplitude" in cname:
                amps = arr[arr > 0]
                saccade_amplitudes = amps.tolist()
                n_saccades = len(amps)
            else:
                transitions = np.diff((arr > 0).astype(int))
                n_saccades = int(np.sum(transitions > 0))
            break

    result["n_saccades"] = n_saccades
    result["saccade_rate_per_min"] = round(n_saccades / total_seconds * 60, 2) if total_seconds > 0 else None
    result["mean_saccade_amplitude"] = float(np.mean(saccade_amplitudes)) if saccade_amplitudes else None

    # Fixations
    n_fixations = 0
    fixation_durations: list[float] = []
    for cname in ["fixation", "fixations", "is_fixation", "fixation_duration"]:
        if cname in cols:
            arr = df[col_map[cname]].fillna(0).to_numpy()
            if "duration" in cname:
                durs = arr[arr > 0]
                fixation_durations = durs.tolist()
                n_fixations = len(durs)
            else:
                transitions = np.diff((arr > 0).astype(int))
                n_fixations = int(np.sum(transitions > 0))
            break

    result["n_fixations"] = n_fixations
    result["fixation_rate_per_min"] = round(n_fixations / total_seconds * 60, 2) if total_seconds > 0 else None
    result["mean_fixation_duration_ms"] = float(np.mean(fixation_durations)) if fixation_durations else None

    # Gaze dispersion (std of gaze position)
    for xcol in ["gaze_x", "x_gaze", "x_pos", "gazepoint_x"]:
        for ycol in ["gaze_y", "y_gaze", "y_pos", "gazepoint_y"]:
            if xcol in cols and ycol in cols:
                x = df[col_map[xcol]].to_numpy(dtype=float)
                y = df[col_map[ycol]].to_numpy(dtype=float)
                valid = ~(np.isnan(x) | np.isnan(y))
                if valid.sum() > 10:
                    result["gaze_dispersion_x"] = float(np.std(x[valid]))
                    result["gaze_dispersion_y"] = float(np.std(y[valid]))
                break

    result["total_seconds_analyzed"] = total_seconds
    result["columns_available"] = list(df.columns)
    return result


def _eyetrack_from_edf(p: Path, start_time: float, duration: float | None) -> dict[str, Any]:
    """Detect eye metrics from EOG channels in an EDF file."""
    from mcp_physio.io.edf import read_edf_header, read_edf_signal
    from mcp_physio.modality import infer_modality_from_label

    hdr = read_edf_header(p)
    eog_channels = [ch["label"] for ch in hdr["channels"]
                    if infer_modality_from_label(ch["label"]) == "eog"]

    if not eog_channels:
        return {"error": "No EOG/gaze channels found in EDF file.", "error_type": "ValueError"}

    result: dict[str, Any] = {"eog_channels_used": eog_channels}
    from scipy.signal import find_peaks

    for ch in eog_channels[:2]:  # Process first two EOG channels
        signal, sfreq = read_edf_signal(p, ch, start_time, duration)
        total_seconds = len(signal) / sfreq

        # Blink detection via amplitude peaks
        peaks, _ = find_peaks(np.abs(signal), height=np.std(signal) * 3, distance=int(0.1 * sfreq))
        n_blinks = len(peaks)
        result[f"{ch}_n_blinks"] = n_blinks
        result[f"{ch}_blink_rate_per_min"] = round(n_blinks / total_seconds * 60, 2)

    result["total_seconds_analyzed"] = total_seconds if eog_channels else 0
    return result


def headmotion_summary(
    path: str,
    start_time: float = 0.0,
    duration: float | None = None,
) -> dict[str, Any]:
    """Summarize head motion data from BIDS motion TSV or head-position channels.

    Returns: mean_position, position_range, total_displacement, mean_speed,
    peak_speed for X/Y/Z axes (or yaw/pitch/roll if available).
    """
    try:
        p = _resolve(path)
        suffix = p.suffix.lower()
        suffix2 = "".join(p.suffixes[-2:]).lower()

        if suffix2 == ".tsv.gz" or suffix == ".tsv":
            return _headmotion_from_tsv(p, start_time, duration)

        if suffix in (".edf", ".bdf"):
            return _headmotion_from_edf(p, start_time, duration)

        return {"error": f"Unsupported format for head motion: {p.suffix}", "error_type": "ValueError"}
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _headmotion_from_tsv(p: Path, start_time: float, duration: float | None) -> dict[str, Any]:
    from mcp_physio.io.tsv import read_bids_physio_tsv

    df, sidecar = read_bids_physio_tsv(p, start_time, duration)
    sfreq = float(sidecar.get("SamplingFrequency", 1.0))
    cols_lower = {c.lower(): c for c in df.columns}

    # Detect position axes
    axes: dict[str, str] = {}
    for ax in ["x", "y", "z", "yaw", "pitch", "roll"]:
        for candidate in [ax, f"pos_{ax}", f"{ax}_pos", f"head_{ax}", f"position_{ax}"]:
            if candidate.lower() in cols_lower:
                axes[ax] = cols_lower[candidate.lower()]
                break

    result: dict[str, Any] = {"axes_detected": list(axes.keys()), "columns_available": list(df.columns)}
    total_displacement = 0.0

    for ax, col in axes.items():
        arr = df[col].to_numpy(dtype=float)
        valid = arr[~np.isnan(arr)]
        if len(valid) < 2:
            continue
        speed = np.abs(np.diff(valid)) * sfreq
        result[f"{ax}_mean"] = float(np.mean(valid))
        result[f"{ax}_range"] = float(np.ptp(valid))
        result[f"{ax}_mean_speed"] = float(np.mean(speed))
        result[f"{ax}_peak_speed"] = float(np.max(speed))
        if ax in ("x", "y", "z"):
            total_displacement += float(np.sum(np.abs(np.diff(valid))))

    result["total_displacement_units"] = total_displacement
    result["total_seconds_analyzed"] = len(df) / sfreq if sfreq > 0 else 0
    return result


def _headmotion_from_edf(p: Path, start_time: float, duration: float | None) -> dict[str, Any]:
    from mcp_physio.io.edf import read_edf_header
    hdr = read_edf_header(p)
    motion_cols = [ch["label"] for ch in hdr["channels"]
                   if any(kw in ch["label"].lower() for kw in ["pos", "motion", "accel", "gyro", "x", "y", "z"])]
    return {
        "note": "Head motion from EDF: pass the specific BIDS motion TSV for full analysis.",
        "possible_motion_channels": motion_cols[:10],
    }

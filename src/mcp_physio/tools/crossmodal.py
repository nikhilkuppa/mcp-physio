"""Cross-modal analysis tools: align_modalities, compare_conditions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _resolve_bids(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"BIDS root not found: {p}")
    return p


def align_modalities(
    bids_root: str,
    subject: str,
    task: str,
    run: str | None = None,
    modalities: list[str] | None = None,
) -> dict[str, Any]:
    """Return a unified time-aligned manifest for a given BIDS subject/task.

    For each modality stream found, reports: modality, file_path, sample_rate,
    n_samples, t0_offset_seconds, sync_method. This lets an agent understand
    the temporal relationship between EEG, eye tracking, physiology, and events.
    """
    try:
        p = _resolve_bids(bids_root)
        from mcp_physio.io.bids import query_bids_recordings

        recordings = query_bids_recordings(p, subject=subject, task=task, run=run)
        if not recordings:
            return {"error": f"No recordings found for sub-{subject} task-{task}",
                    "error_type": "FileNotFoundError"}

        if modalities:
            recordings = [r for r in recordings if any(m.lower() in r.get("modality", "").lower()
                                                        for m in modalities)]

        streams = []
        stimulus_duration = None
        for rec in recordings:
            fp = Path(rec["file_path"])
            stream: dict[str, Any] = {
                "modality": rec.get("modality", "unknown"),
                "file_path": rec["file_path"],
                "sample_rate": rec.get("sample_rate_hz"),
                "n_samples": None,
                "t0_offset_seconds": 0.0,
                "sync_method": "BIDS-filename-aligned",
            }

            # Get sample count and rate from file if possible
            try:
                suf = fp.suffix.lower()
                suf2 = "".join(fp.suffixes[-2:]).lower()
                if suf in (".edf", ".bdf"):
                    import pyedflib
                    f = pyedflib.EdfReader(str(fp))
                    stream["sample_rate"] = f.getSampleFrequency(0)
                    stream["n_samples"] = int(f.getNSamples()[0])
                    stream["duration_seconds"] = float(f.file_duration)
                    if stimulus_duration is None:
                        stimulus_duration = float(f.file_duration)
                    f.close()
                elif suf2 == ".tsv.gz" or suf == ".tsv":
                    import pandas as pd
                    df = pd.read_csv(str(fp), sep="\t", nrows=1)
                    stream["columns"] = list(df.columns)
                    # full row count
                    df_full = pd.read_csv(str(fp), sep="\t")
                    stream["n_samples"] = len(df_full)
            except Exception as ex:
                stream["read_error"] = str(ex)

            streams.append(stream)

        # Check for events.tsv
        events_files = list(p.glob(f"**/*sub-{subject.lstrip('sub-')}*task-{task}*_events.tsv"))
        events_info = None
        if events_files:
            import pandas as pd
            df_ev = pd.read_csv(str(events_files[0]), sep="\t")
            events_info = {
                "events_file": str(events_files[0]),
                "n_events": len(df_ev),
                "trial_types": df_ev["trial_type"].unique().tolist() if "trial_type" in df_ev.columns else [],
            }
            if stimulus_duration is None and "onset" in df_ev.columns:
                max_onset = df_ev["onset"].max()
                dur_col = df_ev["duration"].max() if "duration" in df_ev.columns else 0
                stimulus_duration = float(max_onset + dur_col)

        return {
            "subject": subject,
            "task": task,
            "run": run,
            "stimulus_duration": stimulus_duration,
            "n_streams": len(streams),
            "modality_streams": streams,
            "events": events_info,
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


# Metric computation registry
METRIC_REGISTRY: dict[str, str] = {
    "alpha_power": "eeg",
    "mean_hr": "ecg",
    "hrv_rmssd": "ecg",
    "blink_rate": "gaze",
    "saccade_rate": "gaze",
    "pupil_size": "gaze",
}


def compare_conditions(
    bids_root: str,
    subject: str | list[str],
    task: str,
    condition_a_filter: dict[str, Any],
    condition_b_filter: dict[str, Any],
    metric: str,
    channel: str | None = None,
) -> dict[str, Any]:
    """Compare a physiological metric across two experimental conditions.

    Conditions are defined by events.tsv column filters (e.g. {"attention": "attentive"}
    vs {"attention": "distracted"}).

    Supported metrics: alpha_power, mean_hr, hrv_rmssd, blink_rate, saccade_rate, pupil_size.

    Returns: condition_a (metric value), condition_b (metric value), difference,
    percent_change, n_subjects.

    This is the headline tool — one call to reproduce published findings like
    "alpha power is higher when distracted."
    """
    try:
        if metric not in METRIC_REGISTRY:
            return {
                "error": f"Unknown metric '{metric}'. Choose from: {list(METRIC_REGISTRY.keys())}",
                "error_type": "ValueError",
            }

        subjects = [subject] if isinstance(subject, str) else subject
        p = _resolve_bids(bids_root)

        results_a: list[float] = []
        results_b: list[float] = []
        per_subject: list[dict[str, Any]] = []

        for sub in subjects:
            try:
                sub_result = _compute_metric_per_conditions(
                    p, sub, task, condition_a_filter, condition_b_filter, metric, channel
                )
                if "error" not in sub_result:
                    results_a.append(sub_result["condition_a_value"])
                    results_b.append(sub_result["condition_b_value"])
                per_subject.append({"subject": sub, **sub_result})
            except Exception as ex:
                per_subject.append({"subject": sub, "error": str(ex)})

        if not results_a or not results_b:
            return {"error": "No valid data computed for any subject.", "error_type": "RuntimeError",
                    "per_subject": per_subject}

        mean_a = float(np.mean(results_a))
        mean_b = float(np.mean(results_b))
        diff = mean_a - mean_b
        pct_change = diff / mean_b * 100 if mean_b != 0 else None

        return {
            "metric": metric,
            "condition_a_filter": condition_a_filter,
            "condition_b_filter": condition_b_filter,
            "condition_a": mean_a,
            "condition_b": mean_b,
            "difference": diff,
            "percent_change": pct_change,
            "n_subjects": len(results_a),
            "per_subject": per_subject,
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _compute_metric_per_conditions(
    bids_root: Path,
    subject: str,
    task: str,
    filter_a: dict,
    filter_b: dict,
    metric: str,
    channel: str | None,
) -> dict[str, Any]:
    """Compute a metric for two conditions for one subject."""
    import pandas as pd


    # Find events file
    sub_clean = subject.lstrip("sub-")
    events_files = sorted(bids_root.glob(f"**/*sub-{sub_clean}*task-{task}*_events.tsv"))
    if not events_files:
        raise FileNotFoundError(f"No events.tsv for sub-{sub_clean} task-{task}")

    df_ev = pd.read_csv(str(events_files[0]), sep="\t")

    def _filter_events(df: pd.DataFrame, filt: dict) -> pd.DataFrame:
        mask = pd.Series([True] * len(df), index=df.index)
        for col, val in filt.items():
            if col in df.columns:
                mask &= df[col].astype(str) == str(val)
        return df[mask]

    events_a = _filter_events(df_ev, filter_a)
    events_b = _filter_events(df_ev, filter_b)

    if events_a.empty or events_b.empty:
        raise ValueError(f"Condition filters returned empty event sets. "
                         f"Condition A: {len(events_a)}, B: {len(events_b)}")

    val_a = _compute_metric_for_events(bids_root, subject, task, events_a, metric, channel)
    val_b = _compute_metric_for_events(bids_root, subject, task, events_b, metric, channel)

    return {
        "condition_a_value": val_a,
        "condition_b_value": val_b,
        "condition_a_n_events": len(events_a),
        "condition_b_n_events": len(events_b),
    }


def _compute_metric_for_events(
    bids_root: Path,
    subject: str,
    task: str,
    events_df: Any,
    metric: str,
    channel: str | None,
) -> float:
    """Compute mean metric value over the windows defined by events."""
    from mcp_physio.io.bids import query_bids_recordings

    modality_needed = METRIC_REGISTRY[metric]
    recordings = query_bids_recordings(bids_root, subject=subject, task=task, modality=modality_needed)

    values: list[float] = []

    for rec in recordings:
        fp = Path(rec["file_path"])
        try:
            for _, row in events_df.iterrows():
                onset = float(row.get("onset", 0))
                dur = float(row.get("duration", 2.0))
                val = _extract_metric(fp, metric, channel, onset, dur)
                if val is not None and not np.isnan(val):
                    values.append(val)
        except Exception:
            continue

    if not values:
        # Try to compute over all time if no window-based extraction worked
        for rec in recordings:
            fp = Path(rec["file_path"])
            try:
                val = _extract_metric(fp, metric, channel, 0, None)
                if val is not None and not np.isnan(val):
                    values.append(val)
                    break
            except Exception:
                continue

    if not values:
        raise ValueError(f"Could not compute metric '{metric}' from {len(recordings)} recordings.")
    return float(np.mean(values))


def _extract_metric(fp: Path, metric: str, channel: str | None, start: float, duration: float | None) -> float | None:
    """Extract a single metric value from a file window."""
    suf = fp.suffix.lower()
    suf2 = "".join(fp.suffixes[-2:]).lower()

    if metric == "alpha_power":
        from mcp_physio.tools.analysis import compute_signal_stats
        ch = channel or _guess_channel(fp, "eeg")
        if not ch:
            return None
        result = compute_signal_stats(str(fp), ch, start, duration, modality="eeg")
        bp = result.get("band_powers", {})
        return bp.get("alpha_8_13hz")

    elif metric in ("mean_hr", "hrv_rmssd"):
        from mcp_physio.tools.analysis import compute_hrv
        ch = channel or _guess_channel(fp, "ecg")
        if not ch:
            return None
        result = compute_hrv(str(fp), ecg_channel=ch, start_time=start, duration=duration)
        if "time_domain" in result:
            return result["time_domain"]["mean_hr_bpm"] if metric == "mean_hr" else result["time_domain"]["rmssd_ms"]
        return None

    elif metric in ("blink_rate", "saccade_rate", "pupil_size"):
        if suf2 == ".tsv.gz" or suf == ".tsv":
            from mcp_physio.tools.behavior import eyetrack_summary
            result = eyetrack_summary(str(fp), start, duration)
            if metric == "blink_rate":
                return result.get("blink_rate_per_min")
            elif metric == "saccade_rate":
                return result.get("saccade_rate_per_min")
            elif metric == "pupil_size":
                return result.get("mean_pupil_size")
        return None

    return None


def _guess_channel(fp: Path, modality: str) -> str | None:
    """Guess an appropriate channel label for a modality from a file."""
    from mcp_physio.modality import infer_modality_from_label
    try:
        suf = fp.suffix.lower()
        if suf in (".edf", ".bdf"):
            from mcp_physio.io.edf import read_edf_header
            hdr = read_edf_header(fp)
            for ch in hdr["channels"]:
                if infer_modality_from_label(ch["label"]) == modality:
                    return ch["label"]
        elif suf == ".fif":
            from mcp_physio.io.fif import read_fif_header
            hdr = read_fif_header(fp)
            for ch in hdr["channels"]:
                if infer_modality_from_label(ch["label"]) == modality:
                    return ch["label"]
    except Exception:
        pass
    return None

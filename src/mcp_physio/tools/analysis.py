"""Signal analysis tools: compute_signal_stats, detect_events, compute_hrv, extract_epochs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mcp_physio.modality import infer_modality_from_label, normalize_modality


def _load_signal(path: str, channel: str, start_time: float, duration: float | None) -> tuple[np.ndarray, float, str]:
    """Load a signal from EDF/BDF/FIF/TSV, returning (signal, sfreq, fmt)."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    suffix = p.suffix.lower()
    suffix2 = "".join(p.suffixes[-2:]).lower()

    if suffix == ".bdf" or suffix == ".edf":
        from mcp_physio.io.edf import read_edf_signal
        signal, sfreq = read_edf_signal(p, channel, start_time, duration)
        return signal, sfreq, suffix.upper().lstrip(".")

    if suffix == ".fif":
        from mcp_physio.io.fif import read_fif_signal
        signal, sfreq = read_fif_signal(p, channel, start_time, duration)
        return signal, sfreq, "FIF"

    if suffix2 == ".tsv.gz" or suffix == ".tsv":
        from mcp_physio.io.tsv import get_column_signal, read_bids_physio_tsv
        df, sidecar = read_bids_physio_tsv(p, start_time, duration)
        signal = get_column_signal(df, channel)
        sfreq = float(sidecar.get("SamplingFrequency", 1.0))
        return signal, sfreq, "TSV"

    raise ValueError(f"Unsupported file format: {p.suffix}")


def compute_signal_stats(
    path: str,
    channel: str,
    start_time: float = 0.0,
    duration: float | None = None,
    modality: str | None = None,
) -> dict[str, Any]:
    """Compute summary statistics for a physiological signal channel.

    Returns generic stats (mean, std, min, max, peak-to-peak, RMS) plus
    modality-specific derived metrics:
    - EEG: band powers (delta, theta, alpha, beta, gamma) via Welch PSD
    - ECG: mean HR, HRV RMSSD, HRV SDNN via NeuroKit2
    - resp: mean breathing rate, breath-to-breath variability

    Modality is auto-detected from channel label if not provided.
    """
    try:
        signal, sfreq, fmt = _load_signal(path, channel, start_time, duration)
        signal = signal[~np.isnan(signal)]  # drop NaNs

        inferred = normalize_modality(modality) or infer_modality_from_label(channel)

        stats: dict[str, Any] = {
            "channel": channel,
            "modality": inferred,
            "n_samples": len(signal),
            "duration_seconds": len(signal) / sfreq,
            "sample_rate_hz": sfreq,
            "mean": float(np.mean(signal)),
            "std": float(np.std(signal)),
            "min": float(np.min(signal)),
            "max": float(np.max(signal)),
            "peak_to_peak": float(np.ptp(signal)),
            "rms": float(np.sqrt(np.mean(signal**2))),
        }

        # Modality-specific metrics
        if inferred == "eeg" and len(signal) > sfreq * 2:
            stats["band_powers"] = _compute_band_powers(signal, sfreq)

        elif inferred == "ecg" and len(signal) > sfreq * 5:
            stats["ecg_metrics"] = _compute_ecg_metrics(signal, sfreq)

        elif inferred == "resp" and len(signal) > sfreq * 5:
            stats["resp_metrics"] = _compute_resp_metrics(signal, sfreq)

        return stats
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _compute_band_powers(signal: np.ndarray, sfreq: float) -> dict[str, float]:
    """Compute EEG band powers via Welch PSD."""
    from scipy.signal import welch

    freqs, psd = welch(signal, fs=sfreq, nperseg=min(int(sfreq * 4), len(signal)))
    bands = {
        "delta_0.5_4hz": (0.5, 4.0),
        "theta_4_8hz": (4.0, 8.0),
        "alpha_8_13hz": (8.0, 13.0),
        "beta_13_30hz": (13.0, 30.0),
        "gamma_30_45hz": (30.0, 45.0),
    }
    result: dict[str, float] = {}
    total_power = 0.0
    for band_name, (flo, fhi) in bands.items():
        idx = np.where((freqs >= flo) & (freqs <= fhi))[0]
        power = float(np.trapezoid(psd[idx], freqs[idx])) if len(idx) > 0 else 0.0
        result[band_name] = power
        total_power += power

    result["total_power"] = total_power
    # Relative powers
    for band_name in list(bands.keys()):
        if total_power > 0:
            result[f"{band_name}_relative"] = result[band_name] / total_power
    return result


def _compute_ecg_metrics(signal: np.ndarray, sfreq: float) -> dict[str, Any]:
    """Compute basic ECG metrics via NeuroKit2."""
    try:
        import neurokit2 as nk
        signals, info = nk.ecg_process(signal, sampling_rate=int(sfreq))
        hrv = nk.hrv_time(signals, sampling_rate=int(sfreq), show=False)
        return {
            "mean_hr_bpm": float(hrv.get("HRV_MeanNN", [np.nan]).iloc[0]) if hasattr(hrv.get("HRV_MeanNN", None), "iloc") else float(np.nanmean(np.diff(info["ECG_R_Peaks"]) / sfreq * 60)) if info.get("ECG_R_Peaks") is not None else None,
            "hrv_rmssd_ms": float(hrv["HRV_RMSSD"].iloc[0]) if "HRV_RMSSD" in hrv else None,
            "hrv_sdnn_ms": float(hrv["HRV_SDNN"].iloc[0]) if "HRV_SDNN" in hrv else None,
            "n_rpeaks": len(info.get("ECG_R_Peaks", [])),
        }
    except Exception as e:
        return {"error": str(e)}


def _compute_resp_metrics(signal: np.ndarray, sfreq: float) -> dict[str, Any]:
    """Compute respiration rate metrics via NeuroKit2."""
    try:
        import neurokit2 as nk
        rsp_signals, info = nk.rsp_process(signal, sampling_rate=int(sfreq))
        rate = rsp_signals["RSP_Rate"].dropna()
        peaks = info.get("RSP_Peaks", np.array([]))
        if len(peaks) > 1:
            ibi = np.diff(peaks) / sfreq
            variability = float(np.std(ibi))
        else:
            variability = None
        return {
            "mean_breathing_rate_bpm": float(rate.mean()) if len(rate) > 0 else None,
            "breath_to_breath_variability_s": variability,
            "n_breaths": len(peaks),
        }
    except Exception as e:
        return {"error": str(e)}


def detect_events(
    path: str,
    channel: str,
    event_type: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified event detection across physiological signal channels.

    Supported event_type values:
    - 'r_peaks': ECG QRS detection via NeuroKit2
    - 'breaths': Respiration peak detection via NeuroKit2
    - 'blinks': EOG threshold-based blink detection
    - 'artifacts_amplitude': Generic amplitude threshold artifact detection
    - 'artifacts_ica': MNE ICA-based artifact detection for EEG

    Returns: event_type, n_events, events (list of {onset, duration, amplitude}), method_used.
    """
    try:
        p_params = params or {}
        signal, sfreq, fmt = _load_signal(path, channel, 0, None)

        if event_type == "r_peaks":
            return _detect_rpeaks(signal, sfreq, p_params)
        elif event_type == "breaths":
            return _detect_breaths(signal, sfreq, p_params)
        elif event_type == "blinks":
            return _detect_blinks(signal, sfreq, p_params)
        elif event_type == "artifacts_amplitude":
            return _detect_amplitude_artifacts(signal, sfreq, p_params)
        elif event_type == "artifacts_ica":
            return _detect_ica_artifacts(path, channel, p_params)
        else:
            return {"error": f"Unknown event_type: '{event_type}'. "
                    "Choices: r_peaks, breaths, blinks, artifacts_amplitude, artifacts_ica",
                    "error_type": "ValueError"}
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _detect_rpeaks(signal: np.ndarray, sfreq: float, params: dict) -> dict[str, Any]:
    import neurokit2 as nk
    method = params.get("method", "pantompkins1985")
    _, info = nk.ecg_process(signal, sampling_rate=int(sfreq), method=method)
    peaks = info.get("ECG_R_Peaks", np.array([]))
    events = [{"onset": float(i / sfreq), "duration": 0.0, "amplitude": float(signal[i])}
               for i in peaks if i < len(signal)]
    return {"event_type": "r_peaks", "n_events": len(events), "events": events, "method_used": method}


def _detect_breaths(signal: np.ndarray, sfreq: float, params: dict) -> dict[str, Any]:
    import neurokit2 as nk
    _, info = nk.rsp_process(signal, sampling_rate=int(sfreq))
    peaks = info.get("RSP_Peaks", np.array([]))
    events = [{"onset": float(i / sfreq), "duration": 0.0, "amplitude": float(signal[i])}
               for i in peaks if i < len(signal)]
    return {"event_type": "breaths", "n_events": len(events), "events": events, "method_used": "neurokit2_rsp_process"}


def _detect_blinks(signal: np.ndarray, sfreq: float, params: dict) -> dict[str, Any]:
    threshold = params.get("threshold_uv", 100.0)
    from scipy.signal import find_peaks
    peaks, props = find_peaks(np.abs(signal), height=threshold, distance=int(0.1 * sfreq))
    events = [{"onset": float(i / sfreq), "duration": 0.3, "amplitude": float(signal[i])}
               for i in peaks]
    return {"event_type": "blinks", "n_events": len(events), "events": events,
            "method_used": f"amplitude_threshold_{threshold}uV"}


def _detect_amplitude_artifacts(signal: np.ndarray, sfreq: float, params: dict) -> dict[str, Any]:
    threshold = params.get("threshold", float(np.std(signal) * 5))
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(np.abs(signal), height=threshold)
    events = [{"onset": float(i / sfreq), "duration": 0.0, "amplitude": float(signal[i])}
               for i in peaks]
    return {"event_type": "artifacts_amplitude", "n_events": len(events), "events": events,
            "method_used": f"amplitude_threshold_{threshold:.3f}"}


def _detect_ica_artifacts(path: str, channel: str, params: dict) -> dict[str, Any]:
    try:
        import mne
        p = Path(path).expanduser().resolve()
        if p.suffix.lower() in (".edf", ".bdf"):
            raw = mne.io.read_raw_edf(str(p), preload=True, verbose=False) if p.suffix.lower() == ".edf" \
                else mne.io.read_raw_bdf(str(p), preload=True, verbose=False)
        elif p.suffix.lower() == ".fif":
            raw = mne.io.read_raw_fif(str(p), preload=True, verbose=False)
        else:
            return {"error": "ICA artifact detection requires EDF/BDF/FIF", "error_type": "ValueError"}

        n_components = params.get("n_components", 15)
        ica = mne.preprocessing.ICA(n_components=n_components, random_state=42, verbose=False)
        ica.fit(raw, verbose=False)
        return {
            "event_type": "artifacts_ica",
            "n_events": ica.n_components_,
            "events": [],
            "method_used": "mne_ica",
            "n_components": ica.n_components_,
            "note": "ICA fitted. Use MNE directly to inspect and remove components.",
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def compute_hrv(
    path: str,
    ecg_channel: str | None = None,
    rpeaks_path: str | None = None,
    start_time: float = 0.0,
    duration: float | None = None,
) -> dict[str, Any]:
    """Compute heart rate variability (HRV) metrics.

    Either runs R-peak detection on an ECG channel from path, or consumes
    pre-computed R-peak timestamps from a BIDS sidecar TSV (e.g. BBBD *_cardiac.tsv.gz).

    Returns time-domain metrics: RMSSD, SDNN, pNN50, mean_hr_bpm
    and frequency-domain metrics: LF_power, HF_power, LF_HF_ratio.
    """
    try:
        import neurokit2 as nk

        rpeaks_sec: np.ndarray

        if rpeaks_path is not None:
            # Load pre-computed R-peak timestamps
            rp = Path(rpeaks_path).expanduser().resolve()
            if not rp.exists():
                raise FileNotFoundError(f"R-peaks file not found: {rp}")
            from mcp_physio.io.tsv import read_tsv
            df = read_tsv(rp)
            # Common column names for R-peak timestamps in BIDS physio sidecars
            for col in ["rpeak_time", "R_peak", "onset", "timestamp", df.columns[0]]:
                if col in df.columns:
                    rpeaks_sec = df[col].dropna().to_numpy(dtype=float)
                    break
            else:
                rpeaks_sec = df.iloc[:, 0].dropna().to_numpy(dtype=float)

            # Filter to window
            if start_time > 0:
                rpeaks_sec = rpeaks_sec[rpeaks_sec >= start_time]
            if duration is not None:
                rpeaks_sec = rpeaks_sec[rpeaks_sec < start_time + duration]

            rri_ms = np.diff(rpeaks_sec) * 1000
        elif ecg_channel is not None:
            signal, sfreq, _ = _load_signal(path, ecg_channel, start_time, duration)
            _, info = nk.ecg_process(signal, sampling_rate=int(sfreq))
            peak_indices = info.get("ECG_R_Peaks", np.array([]))
            rpeaks_sec = peak_indices / sfreq
            rri_ms = np.diff(peak_indices) / sfreq * 1000
        else:
            return {"error": "Must provide either ecg_channel or rpeaks_path.", "error_type": "ValueError"}

        if len(rri_ms) < 3:
            return {"error": "Too few R-R intervals to compute HRV.", "error_type": "ValueError"}

        # Time-domain HRV
        rmssd = float(np.sqrt(np.mean(np.diff(rri_ms) ** 2)))
        sdnn = float(np.std(rri_ms))
        mean_hr = float(60000.0 / np.mean(rri_ms))
        pnn50 = float(np.mean(np.abs(np.diff(rri_ms)) > 50) * 100)

        # Frequency-domain HRV via NeuroKit2
        freq_hrv: dict[str, Any] = {}
        try:
            hrv_df = nk.hrv_frequency(rpeaks_sec * 1000, sampling_rate=1000, show=False)
            freq_hrv = {
                "lf_power": float(hrv_df["HRV_LF"].iloc[0]) if "HRV_LF" in hrv_df else None,
                "hf_power": float(hrv_df["HRV_HF"].iloc[0]) if "HRV_HF" in hrv_df else None,
                "lf_hf_ratio": float(hrv_df["HRV_LFHF"].iloc[0]) if "HRV_LFHF" in hrv_df else None,
            }
        except Exception:
            freq_hrv = {"note": "Frequency-domain HRV could not be computed (too short segment?)."}

        return {
            "n_rpeaks": len(rpeaks_sec),
            "n_rr_intervals": len(rri_ms),
            "mean_rri_ms": float(np.mean(rri_ms)),
            "time_domain": {
                "rmssd_ms": rmssd,
                "sdnn_ms": sdnn,
                "pnn50_pct": pnn50,
                "mean_hr_bpm": mean_hr,
            },
            "frequency_domain": freq_hrv,
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def extract_epochs(
    path: str,
    event_description: str,
    tmin: float,
    tmax: float,
    channels: list[str] | None = None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Extract stimulus-locked or event-locked epochs from any modality.

    Saves a numpy .npy file plus a metadata JSON. Returns n_epochs, shape,
    channels, output_path, metadata_path.
    """
    try:
        import json

        import mne

        from mcp_physio.workdir import resolve_output_path

        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")

        # Load raw
        suffix = p.suffix.lower()
        if suffix == ".edf":
            raw = mne.io.read_raw_edf(str(p), preload=True, verbose=False)
        elif suffix == ".bdf":
            raw = mne.io.read_raw_bdf(str(p), preload=True, verbose=False)
        elif suffix == ".fif":
            raw = mne.io.read_raw_fif(str(p), preload=True, verbose=False)
        else:
            return {"error": f"Epoch extraction requires EDF/BDF/FIF, got: {suffix}", "error_type": "ValueError"}

        if channels:
            avail = [c for c in channels if c in raw.ch_names]
            if not avail:
                return {"error": f"None of {channels} found. Available: {raw.ch_names[:10]}", "error_type": "ValueError"}
            raw.pick(avail)

        # Get events
        events_array, event_id = mne.events_from_annotations(raw, verbose=False)
        matching_ids = {k: v for k, v in event_id.items() if event_description.lower() in k.lower()}
        if not matching_ids:
            return {
                "error": f"No events matching '{event_description}' found. Available: {list(event_id.keys())}",
                "error_type": "ValueError",
            }
        target_ids = list(matching_ids.values())
        mask = np.isin(events_array[:, 2], target_ids)
        filtered_events = events_array[mask]

        epochs = mne.Epochs(raw, filtered_events, tmin=tmin, tmax=tmax,
                             baseline=None, preload=True, verbose=False)
        data = epochs.get_data()  # (n_epochs, n_channels, n_times)

        # Determine output path
        if output_path is None:
            stem = p.stem.replace(" ", "_")
            out_npy = resolve_output_path(f"{stem}_epochs.npy")
        else:
            out_npy = Path(output_path).expanduser().resolve()
            out_npy.parent.mkdir(parents=True, exist_ok=True)

        np.save(str(out_npy), data)

        meta_path = out_npy.with_suffix(".json")
        meta = {
            "source_file": str(p),
            "event_description": event_description,
            "tmin": tmin,
            "tmax": tmax,
            "n_epochs": data.shape[0],
            "n_channels": data.shape[1],
            "n_times": data.shape[2],
            "channels": epochs.ch_names,
            "sample_rate_hz": float(epochs.info["sfreq"]),
            "shape": list(data.shape),
        }
        with open(str(meta_path), "w") as fh:
            json.dump(meta, fh, indent=2)

        return {
            "n_epochs": data.shape[0],
            "shape": list(data.shape),
            "channels": epochs.ch_names,
            "output_path": str(out_npy),
            "metadata_path": str(meta_path),
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}

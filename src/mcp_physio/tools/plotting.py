"""Plotting tools: plot_signal, plot_psd, plot_eyetrack_heatmap."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _resolve_output(output_path: str | None, default_name: str) -> Path:
    if output_path:
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    from mcp_physio.workdir import resolve_output_path
    return resolve_output_path(default_name)


def _load_signal(path: str, channel: str, start_time: float, duration: float | None) -> tuple[np.ndarray, float]:
    from mcp_physio.tools.analysis import _load_signal as _ls
    signal, sfreq, _ = _ls(path, channel, start_time, duration)
    return signal, sfreq


def plot_signal(
    path: str,
    channel: str,
    start_time: float,
    duration: float,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Plot a signal window as a PNG with proper time axis and units.

    Output is 1200px wide at 100 dpi. Returns the output file path.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        signal, sfreq = _load_signal(path, channel, start_time, duration)
        times = np.arange(len(signal)) / sfreq + start_time

        # Infer unit from file
        unit = _get_channel_unit(path, channel)

        fig, ax = plt.subplots(figsize=(12, 3), dpi=100)
        ax.plot(times, signal, linewidth=0.5, color="#2166AC")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"{channel} ({unit})" if unit else channel)
        ax.set_title(f"{channel} — {Path(path).name} [{start_time:.1f}–{start_time + duration:.1f}s]")
        ax.margins(x=0)
        fig.tight_layout()

        out = _resolve_output(output_path, f"{Path(path).stem}_{channel}_signal.png")
        fig.savefig(str(out), dpi=100, bbox_inches="tight")
        plt.close(fig)

        return {
            "output_path": str(out),
            "channel": channel,
            "start_time": start_time,
            "duration": duration,
            "n_samples": len(signal),
            "sample_rate_hz": sfreq,
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def plot_psd(
    path: str,
    channel: str,
    start_time: float = 0.0,
    duration: float | None = None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Plot Welch power spectral density on a log scale (0–60 Hz).

    Returns peak_frequency_hz and the output file path.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.signal import welch

        signal, sfreq = _load_signal(path, channel, start_time, duration)
        signal = signal[~np.isnan(signal)]

        nperseg = min(int(sfreq * 4), len(signal))
        freqs, psd = welch(signal, fs=sfreq, nperseg=nperseg)

        # Restrict to 0-60 Hz
        mask = (freqs >= 0) & (freqs <= 60)
        freqs_plot = freqs[mask]
        psd_plot = psd[mask]

        peak_idx = np.argmax(psd_plot)
        peak_freq = float(freqs_plot[peak_idx])

        fig, ax = plt.subplots(figsize=(12, 4), dpi=100)
        ax.semilogy(freqs_plot, psd_plot, color="#D7191C", linewidth=1.2)
        ax.axvline(peak_freq, color="#2166AC", linestyle="--", alpha=0.6,
                   label=f"Peak: {peak_freq:.1f} Hz")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Power spectral density")
        ax.set_title(f"PSD — {channel} ({Path(path).name})")
        ax.legend()
        fig.tight_layout()

        out = _resolve_output(output_path, f"{Path(path).stem}_{channel}_psd.png")
        fig.savefig(str(out), dpi=100, bbox_inches="tight")
        plt.close(fig)

        return {
            "output_path": str(out),
            "channel": channel,
            "peak_frequency_hz": peak_freq,
            "frequency_range_hz": [float(freqs_plot[0]), float(freqs_plot[-1])],
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def plot_eyetrack_heatmap(
    path: str,
    start_time: float = 0.0,
    duration: float | None = None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Plot a 2D gaze density heatmap from a BIDS eyetrack TSV.

    Useful for visualizing where participants looked during a recording segment.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")

        from mcp_physio.io.tsv import read_bids_physio_tsv
        df, sidecar = read_bids_physio_tsv(p, start_time, duration)

        # Find gaze X/Y columns
        cols_lower = {c.lower(): c for c in df.columns}
        xcol = ycol = None
        for xc in ["gaze_x", "x_gaze", "gazepoint_x", "x_pos", "gaze_x_left"]:
            if xc.lower() in cols_lower:
                xcol = cols_lower[xc.lower()]
                break
        for yc in ["gaze_y", "y_gaze", "gazepoint_y", "y_pos", "gaze_y_left"]:
            if yc.lower() in cols_lower:
                ycol = cols_lower[yc.lower()]
                break

        if xcol is None or ycol is None:
            return {"error": f"Gaze X/Y columns not found. Available: {list(df.columns)}",
                    "error_type": "ValueError"}

        x = df[xcol].to_numpy(dtype=float)
        y = df[ycol].to_numpy(dtype=float)
        valid = ~(np.isnan(x) | np.isnan(y))
        x, y = x[valid], y[valid]

        if len(x) < 10:
            return {"error": "Too few valid gaze samples for heatmap.", "error_type": "ValueError"}

        fig, ax = plt.subplots(figsize=(12, 8), dpi=100)
        h = ax.hist2d(x, y, bins=80, cmap="hot", density=True)
        plt.colorbar(h[3], ax=ax, label="Gaze density")
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.set_title(f"Gaze Heatmap — {p.name}")
        ax.invert_yaxis()  # Screen coordinates: y increases downward
        fig.tight_layout()

        out = _resolve_output(output_path, f"{p.stem}_gaze_heatmap.png")
        fig.savefig(str(out), dpi=100, bbox_inches="tight")
        plt.close(fig)

        return {
            "output_path": str(out),
            "n_gaze_samples": int(valid.sum()),
            "x_range": [float(x.min()), float(x.max())],
            "y_range": [float(y.min()), float(y.max())],
        }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _get_channel_unit(path: str, channel: str) -> str | None:
    """Try to look up the unit for a channel."""
    try:
        p = Path(path).expanduser()
        suf = p.suffix.lower()
        if suf in (".edf", ".bdf"):
            from mcp_physio.io.edf import read_edf_header
            hdr = read_edf_header(p)
            for ch in hdr["channels"]:
                if ch["label"].strip().lower() == channel.strip().lower():
                    return ch["unit"]
    except Exception:
        pass
    return None

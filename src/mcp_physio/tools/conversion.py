"""Format conversion tool: convert."""

from __future__ import annotations

from pathlib import Path
from typing import Any

SUPPORTED_CONVERSIONS = {
    "fif": ["EDF→FIF", "BDF→FIF"],
    "edf": ["FIF→EDF"],
    "pickle": ["BIDS-tsv→pickle"],
    "tsv": ["EDF+annotations→BIDS-events-tsv"],
}


def convert(
    path: str,
    target_format: str,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Convert a physiological file to a different format.

    Supported conversions:
    - EDF → FIF (target_format='fif')
    - BDF → FIF (target_format='fif')
    - FIF → EDF (target_format='edf')
    - BIDS TSV → pandas pickle (target_format='pickle')
    - EDF+ annotations → BIDS events.tsv (target_format='tsv')

    Output is written to the working directory (or output_path if provided).
    Returns the output file path.
    """
    try:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")

        fmt = target_format.lower().lstrip(".")

        if fmt == "fif":
            return _to_fif(p, output_path)
        elif fmt == "edf":
            return _to_edf(p, output_path)
        elif fmt == "pickle":
            return _tsv_to_pickle(p, output_path)
        elif fmt in ("tsv", "events_tsv", "bids_events"):
            return _annotations_to_events_tsv(p, output_path)
        else:
            return {
                "error": f"Unsupported target format: '{target_format}'. "
                         f"Supported: fif, edf, pickle, tsv",
                "error_type": "ValueError",
            }
    except Exception as e:
        return {"error": str(e), "error_type": type(e).__name__}


def _resolve_out(output_path: str | None, stem: str, ext: str) -> Path:
    if output_path:
        out = Path(output_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        return out
    from mcp_physio.workdir import resolve_output_path
    return resolve_output_path(f"{stem}{ext}")


def _to_fif(p: Path, output_path: str | None) -> dict[str, Any]:
    """Convert EDF/BDF to MNE FIF format."""
    import mne

    suf = p.suffix.lower()
    if suf == ".edf":
        raw = mne.io.read_raw_edf(str(p), preload=True, verbose=False)
    elif suf == ".bdf":
        raw = mne.io.read_raw_bdf(str(p), preload=True, verbose=False)
    else:
        return {"error": f"Cannot convert {suf} to FIF. Only EDF/BDF supported.",
                "error_type": "ValueError"}

    out = _resolve_out(output_path, p.stem, "_raw.fif")
    raw.save(str(out), overwrite=True, verbose=False)

    return {
        "output_path": str(out),
        "source_format": suf.upper().lstrip("."),
        "target_format": "FIF",
        "n_channels": len(raw.ch_names),
        "duration_seconds": raw.times[-1],
        "sample_rate_hz": raw.info["sfreq"],
    }


def _to_edf(p: Path, output_path: str | None) -> dict[str, Any]:
    """Convert FIF to EDF format via MNE + pyedflib."""
    import mne
    import pyedflib

    if p.suffix.lower() != ".fif":
        return {"error": "FIF→EDF conversion requires a .fif source file.", "error_type": "ValueError"}

    raw = mne.io.read_raw_fif(str(p), preload=True, verbose=False)
    out = _resolve_out(output_path, p.stem, ".edf")

    data = raw.get_data()
    sfreq = int(raw.info["sfreq"])
    n_channels = len(raw.ch_names)

    with pyedflib.EdfWriter(str(out), n_channels, file_type=pyedflib.FILETYPE_EDFPLUS) as writer:
        for i, ch_name in enumerate(raw.ch_names):
            header = pyedflib.highlevel.make_signal_header(
                ch_name, sample_frequency=sfreq,
                physical_min=float(data[i].min()),
                physical_max=float(data[i].max()),
            )
            writer.setSignalHeader(i, header)
        writer.writeSamples(data)

    return {
        "output_path": str(out),
        "source_format": "FIF",
        "target_format": "EDF+",
        "n_channels": n_channels,
        "sample_rate_hz": sfreq,
    }


def _tsv_to_pickle(p: Path, output_path: str | None) -> dict[str, Any]:
    """Convert BIDS TSV (or TSV.gz) to a pandas pickle for fast re-loading."""
    import pandas as pd

    df = pd.read_csv(str(p), sep="\t", low_memory=False)
    out = _resolve_out(output_path, p.stem.replace(".tsv", ""), ".pkl")
    df.to_pickle(str(out))

    return {
        "output_path": str(out),
        "source_format": "TSV",
        "target_format": "pandas-pickle",
        "n_rows": len(df),
        "n_columns": len(df.columns),
        "columns": list(df.columns),
    }


def _annotations_to_events_tsv(p: Path, output_path: str | None) -> dict[str, Any]:
    """Extract EDF+ annotations and save as a BIDS-compatible events.tsv."""
    import pandas as pd

    from mcp_physio.io.edf import detect_edf_variant, read_edf_annotations

    suf = p.suffix.lower()
    if suf not in (".edf", ".bdf"):
        return {"error": "Annotation extraction requires an EDF/EDF+/BDF file.",
                "error_type": "ValueError"}

    events = read_edf_annotations(p)
    if not events:
        return {"error": "No annotations found in file.", "error_type": "ValueError"}

    df = pd.DataFrame([{
        "onset": ev["onset_seconds"],
        "duration": ev["duration_seconds"] if ev["duration_seconds"] is not None else 0,
        "trial_type": ev["description"],
        "value": ev.get("value", ""),
    } for ev in events])

    out = _resolve_out(output_path, p.stem + "_events", ".tsv")
    df.to_csv(str(out), sep="\t", index=False)

    return {
        "output_path": str(out),
        "source_format": detect_edf_variant(p),
        "target_format": "BIDS-events-tsv",
        "n_events": len(df),
    }

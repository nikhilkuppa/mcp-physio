"""BIDS TSV timeseries and sidecar readers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def read_tsv(path: Path) -> pd.DataFrame:
    """Read a BIDS TSV (or TSV.gz) file into a DataFrame."""
    return pd.read_csv(str(path), sep="\t", low_memory=False)


def read_tsv_window(
    path: Path,
    start_time: float = 0.0,
    duration: float | None = None,
    time_col: str = "onset",
) -> pd.DataFrame:
    """Read a BIDS TSV and filter to a time window.

    Tries 'onset' column first, then 'timestamp', then row-based slicing.
    """
    df = read_tsv(path)
    if time_col in df.columns:
        mask = df[time_col] >= start_time
        if duration is not None:
            mask &= df[time_col] < start_time + duration
        return df[mask].reset_index(drop=True)
    return df


def read_bids_physio_tsv(
    path: Path,
    start_time: float = 0.0,
    duration: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read a BIDS physio / eyetrack / motion TSV with its JSON sidecar.

    Returns (dataframe, sidecar_dict).
    """
    import json

    df = read_tsv(path)

    # Determine sample rate from sidecar
    sidecar_path = Path(str(path).replace(".tsv.gz", ".json").replace(".tsv", ".json"))
    sidecar: dict[str, Any] = {}
    if sidecar_path.exists():
        with open(sidecar_path) as fh:
            sidecar = json.load(fh)

    sfreq = sidecar.get("SamplingFrequency", None)

    # Apply time window using sample-based indexing if no time column
    if sfreq and "onset" not in df.columns and "timestamp" not in df.columns:
        start_sample = int(start_time * sfreq)
        if duration is not None:
            end_sample = start_sample + int(duration * sfreq)
            df = df.iloc[start_sample:end_sample].reset_index(drop=True)
        else:
            df = df.iloc[start_sample:].reset_index(drop=True)
    elif "onset" in df.columns:
        df = read_tsv_window(path, start_time, duration, time_col="onset")
    elif "timestamp" in df.columns:
        df = read_tsv_window(path, start_time, duration, time_col="timestamp")

    return df, sidecar


def get_column_signal(df: pd.DataFrame, column: str) -> np.ndarray:
    """Extract a column from a DataFrame as a float numpy array."""
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found. Available: {list(df.columns)}")
    return df[column].to_numpy(dtype=float, na_value=np.nan)

"""Session-scoped fixtures that download small public files on first run.

Downloads are cached in tests/fixtures/cache/ (gitignored).
If a download fails (no network), tests using that fixture are skipped.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

CACHE_DIR = Path(__file__).parent / "fixtures" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _download(url: str, dest: Path) -> bool:
    """Download url to dest. Returns True on success, False on failure."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    try:
        import urllib.request
        print(f"\n[fixture] Downloading {url} -> {dest.name} ...")
        urllib.request.urlretrieve(url, str(dest))
        return dest.exists() and dest.stat().st_size > 0
    except Exception as e:
        print(f"[fixture] Download failed: {e}")
        if dest.exists():
            dest.unlink()
        return False


@pytest.fixture(scope="session")
def sleep_edf_path() -> Path:
    """Path to a small Sleep-EDF EEG/EOG/ECG file from PhysioNet."""
    dest = CACHE_DIR / "SC4001E0-PSG.edf"
    url = (
        "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/"
        "SC4001E0-PSG.edf"
    )
    if not _download(url, dest):
        pytest.skip("Could not download Sleep-EDF fixture (no network or PhysioNet unavailable).")
    return dest


@pytest.fixture(scope="session")
def mitbih_ecg_path() -> Path:
    """Path to a short MIT-BIH arrhythmia ECG record from PhysioNet."""
    dest = CACHE_DIR / "100.edf"
    url = "https://physionet.org/files/mitdb/1.0.0/100.edf"
    if not _download(url, dest):
        pytest.skip("Could not download MIT-BIH ECG fixture (no network or PhysioNet unavailable).")
    return dest


@pytest.fixture(scope="session")
def bbbd_subject_dir() -> Path:
    """Path to a single BBBD subject directory (from Zenodo 10.5281/zenodo.19241964).

    Downloads the smallest available subject archive.
    """
    dest_dir = CACHE_DIR / "bbbd_sub01"
    if dest_dir.exists() and any(dest_dir.rglob("*.edf")) or any(dest_dir.rglob("*.bdf")):
        return dest_dir

    # Try Zenodo API to find the record files
    try:
        import json
        import urllib.request

        record_id = "19241964"
        api_url = f"https://zenodo.org/api/records/{record_id}"
        with urllib.request.urlopen(api_url, timeout=15) as resp:
            record = json.load(resp)

        files = record.get("files", [])
        # Pick the smallest zip file that looks like a single subject
        zip_files = sorted(
            [f for f in files if f["key"].endswith(".zip")],
            key=lambda f: f["size"],
        )
        if not zip_files:
            pytest.skip("No zip files found in BBBD Zenodo record.")

        target = zip_files[0]  # Smallest archive
        zip_dest = CACHE_DIR / target["key"]
        if not _download(target["links"]["self"], zip_dest):
            pytest.skip("Could not download BBBD fixture from Zenodo (no network).")

        dest_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(zip_dest), "r") as zf:
            zf.extractall(str(dest_dir))
        return dest_dir

    except Exception as e:
        pytest.skip(f"Could not download BBBD fixture: {e}")


@pytest.fixture(scope="session")
def synthetic_edf_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a small synthetic EDF file for tests that don't need a real download."""
    import numpy as np
    import pyedflib

    out = tmp_path_factory.mktemp("synthetic") / "test_synthetic.edf"
    n_channels = 4
    sfreq = 256
    duration_s = 10
    n_samples = sfreq * duration_s

    channel_names = ["EEG Cz", "ECG", "EOG", "Resp"]
    channel_units = ["uV", "mV", "uV", "mV"]
    signals = [
        np.sin(2 * np.pi * 10 * np.linspace(0, duration_s, n_samples)),  # 10 Hz EEG
        np.zeros(n_samples),  # ECG placeholder
        np.zeros(n_samples),  # EOG placeholder
        np.sin(2 * np.pi * 0.2 * np.linspace(0, duration_s, n_samples)),  # ~12 bpm resp
    ]
    # Simulate ECG QRS complexes
    for t in range(1, duration_s):
        idx = int(t * sfreq)
        signals[1][max(0, idx-2):idx+3] = np.array([0.1, 0.5, 2.0, 0.5, 0.1])

    with pyedflib.EdfWriter(str(out), n_channels, file_type=pyedflib.FILETYPE_EDFPLUS) as f:
        headers = []
        for i in range(n_channels):
            h = pyedflib.highlevel.make_signal_header(
                channel_names[i],
                sample_frequency=sfreq,
                physical_min=float(signals[i].min()) - 0.01,
                physical_max=float(signals[i].max()) + 0.01,
                dimension=channel_units[i],
            )
            headers.append(h)
        f.setSignalHeaders(headers)
        f.writeSamples(signals)

    return out

# Test Fixtures

Fixtures are **not committed** to the repository. They are downloaded on first run and cached in `tests/fixtures/cache/` (gitignored).

## Sources

| Fixture | Source | Description |
|---------|--------|-------------|
| `sleep_edf.edf` | PhysioNet Sleep-EDF Cassette | Small EEG/EOG/ECG recording |
| `mitbih_ecg.edf` | PhysioNet MIT-BIH Arrhythmia DB | Short ECG record |
| `bbbd_sub01/` | Zenodo 10.5281/zenodo.19241964 | Single BBBD subject (BIDS multimodal) |

## Download behavior

- Downloads happen automatically via `tests/conftest.py` session-scoped fixtures.
- If a download fails (no network / CI), the test is **skipped** with a descriptive message, not errored.
- To force a re-download, delete the relevant file from `tests/fixtures/cache/`.

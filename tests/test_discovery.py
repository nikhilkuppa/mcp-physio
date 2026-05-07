"""Tests for discovery tools: describe_file, list_channels, read_header, read_annotations."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcp_physio.tools.discovery import describe_file, list_channels, read_annotations, read_header


class TestDescribeFile:
    def test_synthetic_edf(self, synthetic_edf_path: Path) -> None:
        result = describe_file(str(synthetic_edf_path))
        assert "error" not in result
        assert result["n_channels"] == 4
        assert result["duration_seconds"] == pytest.approx(10.0, abs=1.0)
        assert "eeg" in result["modalities_detected"] or len(result["modalities_detected"]) > 0
        assert result["format"] in ("EDF", "EDF+C", "EDF+D")

    def test_sleep_edf(self, sleep_edf_path: Path) -> None:
        result = describe_file(str(sleep_edf_path))
        assert "error" not in result
        assert result["n_channels"] > 0
        assert result["duration_seconds"] > 0

    def test_missing_file(self) -> None:
        result = describe_file("/nonexistent/path/file.edf")
        assert "error" in result
        assert result["error_type"] == "FileNotFoundError"

    def test_directory_non_bids(self, tmp_path: Path) -> None:
        result = describe_file(str(tmp_path))
        # Should return directory or unknown format, not crash
        assert "error" not in result or "format" in result


class TestListChannels:
    def test_synthetic_edf_channels(self, synthetic_edf_path: Path) -> None:
        result = list_channels(str(synthetic_edf_path))
        assert "error" not in result
        assert result["n_channels"] == 4
        channels = result["channels"]
        labels = [ch["label"] for ch in channels]
        # EEG Cz should be detected
        assert any("Cz" in lbl or "EEG" in lbl for lbl in labels)
        # ECG should be detected
        assert any("ECG" in lbl for lbl in labels)

    def test_modality_inference(self, synthetic_edf_path: Path) -> None:
        result = list_channels(str(synthetic_edf_path))
        channels = {ch["label"]: ch["inferred_modality"] for ch in result["channels"]}
        # Check modality inference
        assert any(m == "ecg" for m in channels.values())
        assert any(m == "resp" for m in channels.values())

    def test_sleep_edf_channels(self, sleep_edf_path: Path) -> None:
        result = list_channels(str(sleep_edf_path))
        assert "error" not in result
        assert result["n_channels"] > 0
        assert all("label" in ch and "sample_rate_hz" in ch for ch in result["channels"])


class TestReadHeader:
    def test_synthetic_edf_header(self, synthetic_edf_path: Path) -> None:
        result = read_header(str(synthetic_edf_path))
        assert "error" not in result
        assert result["n_channels"] == 4
        assert "patient_info" in result
        assert "channels" in result

    def test_sleep_edf_header(self, sleep_edf_path: Path) -> None:
        result = read_header(str(sleep_edf_path))
        assert "error" not in result
        assert "format" in result
        assert "duration_seconds" in result


class TestReadAnnotations:
    def test_synthetic_edf_no_annotations(self, synthetic_edf_path: Path) -> None:
        result = read_annotations(str(synthetic_edf_path))
        # May have 0 events or some — either is fine
        assert "n_events" in result
        assert isinstance(result["events"], list)

    def test_sleep_edf_annotations(self, sleep_edf_path: Path) -> None:
        result = read_annotations(str(sleep_edf_path))
        assert "n_events" in result
        # Sleep-EDF should have sleep stage annotations
        if result["n_events"] > 0:
            event = result["events"][0]
            assert "onset_seconds" in event
            assert "description" in event

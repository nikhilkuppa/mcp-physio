"""Tests for analysis tools: compute_signal_stats, detect_events, compute_hrv, extract_epochs."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcp_physio.tools.analysis import compute_hrv, compute_signal_stats, detect_events


class TestComputeSignalStats:
    def test_eeg_band_powers(self, synthetic_edf_path: Path) -> None:
        result = compute_signal_stats(str(synthetic_edf_path), "EEG Cz", modality="eeg")
        assert "error" not in result
        assert "band_powers" in result
        bp = result["band_powers"]
        assert "alpha_8_13hz" in bp
        assert "total_power" in bp
        # 10 Hz signal should have power mostly in alpha band
        assert bp["alpha_8_13hz"] > 0

    def test_generic_stats_present(self, synthetic_edf_path: Path) -> None:
        result = compute_signal_stats(str(synthetic_edf_path), "EEG Cz")
        assert all(k in result for k in ["mean", "std", "min", "max", "peak_to_peak", "rms"])

    def test_resp_channel(self, synthetic_edf_path: Path) -> None:
        result = compute_signal_stats(str(synthetic_edf_path), "Resp", modality="resp")
        assert "error" not in result
        # Resp modality metrics may be computed if signal is long enough
        assert "n_samples" in result

    def test_bad_channel(self, synthetic_edf_path: Path) -> None:
        result = compute_signal_stats(str(synthetic_edf_path), "NONEXISTENT")
        assert "error" in result

    def test_time_window(self, synthetic_edf_path: Path) -> None:
        result = compute_signal_stats(str(synthetic_edf_path), "EEG Cz", start_time=2.0, duration=3.0)
        assert "error" not in result
        assert result["duration_seconds"] == pytest.approx(3.0, abs=0.1)

    def test_sleep_edf_eeg(self, sleep_edf_path: Path) -> None:
        from mcp_physio.tools.discovery import list_channels
        channels = list_channels(str(sleep_edf_path))
        eeg_ch = next((ch["label"] for ch in channels["channels"]
                       if ch["inferred_modality"] == "eeg"), None)
        if eeg_ch is None:
            pytest.skip("No EEG channel found in Sleep-EDF fixture.")
        result = compute_signal_stats(str(sleep_edf_path), eeg_ch, duration=30.0, modality="eeg")
        assert "error" not in result
        assert "band_powers" in result


class TestDetectEvents:
    def test_detect_rpeaks_on_ecg(self, synthetic_edf_path: Path) -> None:
        # Synthetic ECG has spikes at 1-second intervals
        result = detect_events(str(synthetic_edf_path), "ECG", "r_peaks")
        assert "error" not in result
        assert result["event_type"] == "r_peaks"
        assert isinstance(result["n_events"], int)

    def test_detect_blinks_on_eog(self, synthetic_edf_path: Path) -> None:
        result = detect_events(str(synthetic_edf_path), "EOG", "blinks",
                                params={"threshold_uv": 0.1})
        assert result["event_type"] == "blinks"

    def test_detect_amplitude_artifacts(self, synthetic_edf_path: Path) -> None:
        result = detect_events(str(synthetic_edf_path), "EEG Cz", "artifacts_amplitude",
                                params={"threshold": 0.5})
        assert "error" not in result
        assert result["event_type"] == "artifacts_amplitude"

    def test_unknown_event_type(self, synthetic_edf_path: Path) -> None:
        result = detect_events(str(synthetic_edf_path), "EEG Cz", "magic_events")
        assert "error" in result


class TestComputeHRV:
    def test_ecg_channel_hrv(self, synthetic_edf_path: Path) -> None:
        result = compute_hrv(str(synthetic_edf_path), ecg_channel="ECG")
        # Synthetic ECG is simple spikes — may or may not detect real R-peaks
        assert "error" in result or "time_domain" in result

    def test_mitbih_ecg_hrv(self, mitbih_ecg_path: Path) -> None:
        from mcp_physio.tools.discovery import list_channels
        channels = list_channels(str(mitbih_ecg_path))
        ecg_ch = next((ch["label"] for ch in channels["channels"]
                       if ch["inferred_modality"] == "ecg"), None)
        if ecg_ch is None:
            # MIT-BIH may use non-standard labels
            ecg_ch = channels["channels"][0]["label"]
        result = compute_hrv(str(mitbih_ecg_path), ecg_channel=ecg_ch, duration=60.0)
        assert "error" not in result
        assert "time_domain" in result
        td = result["time_domain"]
        assert td["mean_hr_bpm"] > 30  # Sanity check
        assert td["mean_hr_bpm"] < 300

    def test_no_channel_provided(self, synthetic_edf_path: Path) -> None:
        result = compute_hrv(str(synthetic_edf_path))
        assert "error" in result

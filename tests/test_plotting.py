"""Tests for plotting tools: plot_signal, plot_psd, plot_eyetrack_heatmap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mcp_physio.tools.plotting import plot_eyetrack_heatmap, plot_psd, plot_signal


class TestPlotSignal:
    def test_outputs_png(self, synthetic_edf_path: Path, tmp_path: Path) -> None:
        out = tmp_path / "signal.png"
        result = plot_signal(str(synthetic_edf_path), "EEG Cz", 0, 5, output_path=str(out))
        assert "error" not in result
        assert result["output_path"] == str(out)
        assert out.exists()
        assert out.stat().st_size > 1000  # Non-empty PNG

    def test_default_output_path(self, synthetic_edf_path: Path) -> None:
        result = plot_signal(str(synthetic_edf_path), "EEG Cz", 0, 5)
        assert "error" not in result
        assert Path(result["output_path"]).exists()

    def test_bad_channel(self, synthetic_edf_path: Path, tmp_path: Path) -> None:
        result = plot_signal(str(synthetic_edf_path), "NONEXISTENT", 0, 5)
        assert "error" in result


class TestPlotPSD:
    def test_outputs_png(self, synthetic_edf_path: Path, tmp_path: Path) -> None:
        out = tmp_path / "psd.png"
        result = plot_psd(str(synthetic_edf_path), "EEG Cz", output_path=str(out))
        assert "error" not in result
        assert out.exists()

    def test_peak_frequency_near_10hz(self, synthetic_edf_path: Path, tmp_path: Path) -> None:
        out = tmp_path / "psd.png"
        result = plot_psd(str(synthetic_edf_path), "EEG Cz", output_path=str(out))
        assert "error" not in result
        # Synthetic signal is 10 Hz — peak should be near 10 Hz
        assert result["peak_frequency_hz"] == pytest.approx(10.0, abs=2.0)

    def test_sleep_edf_psd(self, sleep_edf_path: Path, tmp_path: Path) -> None:
        from mcp_physio.tools.discovery import list_channels
        channels = list_channels(str(sleep_edf_path))
        eeg_ch = next((ch["label"] for ch in channels["channels"]
                       if ch["inferred_modality"] == "eeg"), None)
        if eeg_ch is None:
            pytest.skip("No EEG channel in Sleep-EDF fixture.")
        out = tmp_path / "sleep_psd.png"
        result = plot_psd(str(sleep_edf_path), eeg_ch, duration=30.0, output_path=str(out))
        assert "error" not in result
        assert out.exists()


class TestPlotEyetrackHeatmap:
    @pytest.fixture
    def eyetrack_tsv(self, tmp_path: Path) -> Path:
        import json
        n = 2000
        df = pd.DataFrame({
            "gaze_x": np.random.normal(960, 200, n),
            "gaze_y": np.random.normal(540, 150, n),
        })
        tsv_path = tmp_path / "sub-01_task-test_eyetrack.tsv"
        df.to_csv(str(tsv_path), sep="\t", index=False)
        (tmp_path / "sub-01_task-test_eyetrack.json").write_text(
            json.dumps({"SamplingFrequency": 500})
        )
        return tsv_path

    def test_outputs_png(self, eyetrack_tsv: Path, tmp_path: Path) -> None:
        out = tmp_path / "heatmap.png"
        result = plot_eyetrack_heatmap(str(eyetrack_tsv), output_path=str(out))
        assert "error" not in result
        assert out.exists()
        assert result["n_gaze_samples"] > 0

    def test_no_gaze_columns(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"time": range(100), "value": range(100)})
        tsv = tmp_path / "test.tsv"
        df.to_csv(str(tsv), sep="\t", index=False)
        result = plot_eyetrack_heatmap(str(tsv))
        assert "error" in result

"""Tests for behavioral tools: eyetrack_summary, headmotion_summary."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mcp_physio.tools.behavior import eyetrack_summary, headmotion_summary


@pytest.fixture
def eyetrack_tsv(tmp_path: Path) -> Path:
    """Create a synthetic BIDS eyetrack TSV for testing."""
    import json

    n_samples = 1000
    sfreq = 500

    df = pd.DataFrame({
        "gaze_x": np.random.uniform(0, 1920, n_samples),
        "gaze_y": np.random.uniform(0, 1080, n_samples),
        "pupil_left": np.random.uniform(3.0, 5.0, n_samples),
        "blink": (np.arange(n_samples) % 200 < 10).astype(int),
        "saccade": (np.arange(n_samples) % 100 < 5).astype(int),
        "fixation": (np.arange(n_samples) % 100 >= 5).astype(int),
    })

    tsv_path = tmp_path / "sub-01_task-test_eyetrack.tsv"
    df.to_csv(str(tsv_path), sep="\t", index=False)

    # JSON sidecar
    (tmp_path / "sub-01_task-test_eyetrack.json").write_text(
        json.dumps({"SamplingFrequency": sfreq})
    )

    return tsv_path


@pytest.fixture
def motion_tsv(tmp_path: Path) -> Path:
    """Create a synthetic BIDS motion TSV for testing."""
    import json

    n_samples = 500
    sfreq = 100
    t = np.arange(n_samples) / sfreq

    df = pd.DataFrame({
        "x": np.sin(2 * np.pi * 0.1 * t) * 10,
        "y": np.cos(2 * np.pi * 0.1 * t) * 5,
        "z": np.random.normal(0, 1, n_samples),
    })

    tsv_path = tmp_path / "sub-01_task-test_motion.tsv"
    df.to_csv(str(tsv_path), sep="\t", index=False)

    (tmp_path / "sub-01_task-test_motion.json").write_text(
        json.dumps({"SamplingFrequency": sfreq})
    )

    return tsv_path


class TestEyetrackSummary:
    def test_basic_summary(self, eyetrack_tsv: Path) -> None:
        result = eyetrack_summary(str(eyetrack_tsv))
        assert "error" not in result
        assert "n_blinks" in result
        assert result["n_blinks"] > 0
        assert "blink_rate_per_min" in result
        assert result["blink_rate_per_min"] is not None

    def test_pupil_size(self, eyetrack_tsv: Path) -> None:
        result = eyetrack_summary(str(eyetrack_tsv))
        assert "mean_pupil_size" in result
        assert 3.0 <= result["mean_pupil_size"] <= 5.0

    def test_gaze_dispersion(self, eyetrack_tsv: Path) -> None:
        result = eyetrack_summary(str(eyetrack_tsv))
        assert "gaze_dispersion_x" in result or "gaze_dispersion_y" in result

    def test_time_window(self, eyetrack_tsv: Path) -> None:
        result = eyetrack_summary(str(eyetrack_tsv), start_time=0.5, duration=1.0)
        assert "error" not in result

    def test_missing_file(self) -> None:
        result = eyetrack_summary("/nonexistent/file.tsv")
        assert "error" in result

    def test_bbbd_eyetrack(self, bbbd_subject_dir: Path) -> None:
        eyetrack_files = list(bbbd_subject_dir.rglob("*_eyetrack*.tsv*"))
        if not eyetrack_files:
            pytest.skip("No eyetrack TSV found in BBBD fixture.")
        result = eyetrack_summary(str(eyetrack_files[0]))
        assert "error" not in result or "columns_available" in result


class TestHeadmotionSummary:
    def test_basic_summary(self, motion_tsv: Path) -> None:
        result = headmotion_summary(str(motion_tsv))
        assert "error" not in result
        assert "axes_detected" in result
        assert len(result["axes_detected"]) > 0

    def test_position_stats(self, motion_tsv: Path) -> None:
        result = headmotion_summary(str(motion_tsv))
        # At least one axis should have stats
        for ax in ["x", "y", "z"]:
            if ax in result.get("axes_detected", []):
                assert f"{ax}_mean" in result
                assert f"{ax}_range" in result
                break

    def test_time_window(self, motion_tsv: Path) -> None:
        result = headmotion_summary(str(motion_tsv), start_time=1.0, duration=2.0)
        assert "error" not in result

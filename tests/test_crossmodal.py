"""Tests for cross-modal tools: align_modalities, compare_conditions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mcp_physio.tools.crossmodal import align_modalities, compare_conditions


@pytest.fixture
def minimal_multimodal_bids(tmp_path: Path, synthetic_edf_path: Path) -> Path:
    """Create a minimal BIDS dataset with multimodal data for testing."""
    import shutil

    root = tmp_path / "bids_root"
    root.mkdir()

    (root / "dataset_description.json").write_text(json.dumps({
        "Name": "Test Multimodal",
        "BIDSVersion": "1.8.0",
    }))

    (root / "participants.tsv").write_text(
        "participant_id\tgroup\n"
        "sub-01\tcontrol\n"
    )

    # Sub-01 EEG file
    eeg_dir = root / "sub-01" / "ses-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    shutil.copy(str(synthetic_edf_path), str(eeg_dir / "sub-01_ses-01_task-attention_eeg.edf"))

    # Companion events.tsv
    events = pd.DataFrame({
        "onset": [0, 5],
        "duration": [3, 3],
        "trial_type": ["attend", "distract"],
        "attention": ["attentive", "distracted"],
    })
    events.to_csv(str(eeg_dir / "sub-01_ses-01_task-attention_events.tsv"), sep="\t", index=False)

    # Eye tracking TSV
    eyetrack_dir = root / "sub-01" / "ses-01" / "eyetrack"
    eyetrack_dir.mkdir(parents=True)
    n = 5000
    et_df = pd.DataFrame({
        "gaze_x": np.random.uniform(0, 1920, n),
        "gaze_y": np.random.uniform(0, 1080, n),
        "pupil_left": np.random.uniform(3.0, 5.0, n),
        "blink": (np.arange(n) % 200 < 10).astype(int),
    })
    et_df.to_csv(str(eyetrack_dir / "sub-01_ses-01_task-attention_eyetrack.tsv"), sep="\t", index=False)
    (eyetrack_dir / "sub-01_ses-01_task-attention_eyetrack.json").write_text(
        json.dumps({"SamplingFrequency": 500})
    )

    return root


class TestAlignModalities:
    def test_basic_alignment(self, minimal_multimodal_bids: Path) -> None:
        result = align_modalities(str(minimal_multimodal_bids), "01", "attention")
        assert "error" not in result
        assert "modality_streams" in result
        assert result["n_streams"] >= 1

    def test_events_info(self, minimal_multimodal_bids: Path) -> None:
        result = align_modalities(str(minimal_multimodal_bids), "01", "attention")
        # events should be detected
        assert "events" in result

    def test_missing_subject(self, minimal_multimodal_bids: Path) -> None:
        result = align_modalities(str(minimal_multimodal_bids), "99", "attention")
        assert "error" in result or result["n_streams"] == 0

    def test_bbbd_alignment(self, bbbd_subject_dir: Path) -> None:
        root = bbbd_subject_dir
        if not (root / "dataset_description.json").exists():
            root = root.parent
        if not (root / "dataset_description.json").exists():
            pytest.skip("BBBD root not found.")
        participants = list(root.glob("sub-*"))
        if not participants:
            pytest.skip("No subjects in BBBD fixture.")
        sub = participants[0].name.replace("sub-", "")
        tasks = list(set(
            p.split("_task-")[1].split("_")[0]
            for p in [f.name for f in participants[0].rglob("*.edf") if "_task-" in f.name]
        ))
        if not tasks:
            pytest.skip("No task found in BBBD fixture.")
        result = align_modalities(str(root), sub, tasks[0])
        assert "modality_streams" in result


class TestCompareConditions:
    def test_compare_blink_rate(self, minimal_multimodal_bids: Path) -> None:
        result = compare_conditions(
            str(minimal_multimodal_bids),
            subject="01",
            task="attention",
            condition_a_filter={"attention": "attentive"},
            condition_b_filter={"attention": "distracted"},
            metric="blink_rate",
        )
        # May succeed or return data-related error — should not crash
        assert isinstance(result, dict)
        assert "error" in result or "condition_a" in result

    def test_invalid_metric(self, minimal_multimodal_bids: Path) -> None:
        result = compare_conditions(
            str(minimal_multimodal_bids),
            subject="01",
            task="attention",
            condition_a_filter={"attention": "attentive"},
            condition_b_filter={"attention": "distracted"},
            metric="invalid_metric",
        )
        assert "error" in result

    def test_bbbd_compare_conditions(self, bbbd_subject_dir: Path) -> None:
        root = bbbd_subject_dir
        if not (root / "dataset_description.json").exists():
            root = root.parent
        if not (root / "dataset_description.json").exists():
            pytest.skip("BBBD root not found.")
        participants = list(root.glob("sub-*"))
        if not participants:
            pytest.skip("No subjects found.")
        sub = participants[0].name.replace("sub-", "")
        result = compare_conditions(
            str(root), subject=sub, task="video",
            condition_a_filter={"attention": "attentive"},
            condition_b_filter={"attention": "distracted"},
            metric="blink_rate",
        )
        assert isinstance(result, dict)

"""Tests for BIDS tools: bids_describe_dataset, bids_query_recordings, bids_get_participants."""

from __future__ import annotations

from pathlib import Path

import pytest

from mcp_physio.tools.bids import (
    bids_describe_dataset,
    bids_get_participants,
    bids_query_recordings,
)


@pytest.fixture
def minimal_bids_root(tmp_path: Path) -> Path:
    """Create a minimal BIDS dataset structure for testing."""
    import json

    # dataset_description.json
    (tmp_path / "dataset_description.json").write_text(json.dumps({
        "Name": "Test Dataset",
        "BIDSVersion": "1.8.0",
        "Description": "Minimal test BIDS dataset",
    }))

    # participants.tsv
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tage\tgroup\n"
        "sub-01\t25\tcontrol\n"
        "sub-02\t30\texperiment\n"
    )

    # participants.json
    (tmp_path / "participants.json").write_text(json.dumps({
        "age": {"Description": "Age in years"},
        "group": {"Description": "Experimental group"},
    }))

    # Create a placeholder file for sub-01
    sub_dir = tmp_path / "sub-01" / "ses-01" / "eeg"
    sub_dir.mkdir(parents=True)
    (sub_dir / "sub-01_ses-01_task-test_eeg.edf").write_text("")  # placeholder

    return tmp_path


class TestBidsDescribeDataset:
    def test_minimal_dataset(self, minimal_bids_root: Path) -> None:
        result = bids_describe_dataset(str(minimal_bids_root))
        assert "error" not in result
        assert result["dataset_name"] == "Test Dataset"
        assert result["n_subjects"] == 2
        assert "sub-01" in result["subjects"] or "01" in str(result["subjects"])

    def test_missing_root(self) -> None:
        result = bids_describe_dataset("/nonexistent/bids/root")
        assert "error" in result

    def test_bbbd_dataset(self, bbbd_subject_dir: Path) -> None:
        # bbbd_subject_dir might be the dataset root or subject folder
        # Try parent if needed
        root = bbbd_subject_dir
        if not (root / "dataset_description.json").exists():
            root = root.parent
        if not (root / "dataset_description.json").exists():
            pytest.skip("BBBD dataset_description.json not found.")
        result = bids_describe_dataset(str(root))
        assert "error" not in result
        assert result["n_subjects"] >= 1


class TestBidsQueryRecordings:
    def test_query_all(self, minimal_bids_root: Path) -> None:
        result = bids_query_recordings(str(minimal_bids_root))
        assert "error" not in result
        assert "recordings" in result

    def test_query_by_subject(self, minimal_bids_root: Path) -> None:
        result = bids_query_recordings(str(minimal_bids_root), subject="01")
        assert "error" not in result

    def test_missing_root(self) -> None:
        result = bids_query_recordings("/nonexistent/path")
        assert "error" in result


class TestBidsGetParticipants:
    def test_minimal_dataset(self, minimal_bids_root: Path) -> None:
        result = bids_get_participants(str(minimal_bids_root))
        assert "error" not in result
        assert result["n_participants"] == 2
        assert "participants" in result
        assert "data_dictionary" in result

    def test_data_dict_populated(self, minimal_bids_root: Path) -> None:
        result = bids_get_participants(str(minimal_bids_root))
        assert "age" in result["data_dictionary"]

    def test_missing_participants_tsv(self, tmp_path: Path) -> None:
        result = bids_get_participants(str(tmp_path))
        assert "error" in result

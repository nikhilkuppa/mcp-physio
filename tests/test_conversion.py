"""Tests for conversion tool: convert."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mcp_physio.tools.conversion import convert


class TestConvertToFif:
    def test_edf_to_fif(self, synthetic_edf_path: Path, tmp_path: Path) -> None:
        out = tmp_path / "output_raw.fif"
        result = convert(str(synthetic_edf_path), "fif", output_path=str(out))
        assert "error" not in result
        assert out.exists()
        assert result["target_format"] == "FIF"
        assert result["n_channels"] == 4

    def test_invalid_source_for_fif(self, tmp_path: Path) -> None:
        fake = tmp_path / "fake.csv"
        fake.write_text("a,b,c\n1,2,3\n")
        result = convert(str(fake), "fif")
        assert "error" in result


class TestConvertTsvToPickle:
    def test_tsv_to_pickle(self, tmp_path: Path) -> None:
        df = pd.DataFrame({"onset": [0, 1, 2], "trial_type": ["a", "b", "c"]})
        tsv = tmp_path / "events.tsv"
        df.to_csv(str(tsv), sep="\t", index=False)

        out = tmp_path / "events.pkl"
        result = convert(str(tsv), "pickle", output_path=str(out))
        assert "error" not in result
        assert out.exists()
        assert result["n_rows"] == 3
        assert result["n_columns"] == 2

        # Verify the pickle loads correctly
        loaded = pd.read_pickle(str(out))
        assert len(loaded) == 3


class TestConvertAnnotationsToEventsTSV:
    def test_edf_annotations_to_tsv(self, sleep_edf_path: Path, tmp_path: Path) -> None:
        from mcp_physio.tools.discovery import read_annotations
        annotations = read_annotations(str(sleep_edf_path))
        if annotations["n_events"] == 0:
            pytest.skip("No annotations in Sleep-EDF fixture.")

        out = tmp_path / "events.tsv"
        result = convert(str(sleep_edf_path), "tsv", output_path=str(out))
        if "error" not in result:
            assert out.exists()
            df = pd.read_csv(str(out), sep="\t")
            assert "onset" in df.columns
            assert len(df) > 0


class TestUnsupportedFormat:
    def test_unsupported_target(self, synthetic_edf_path: Path) -> None:
        result = convert(str(synthetic_edf_path), "parquet")
        assert "error" in result

    def test_missing_source(self) -> None:
        result = convert("/nonexistent/file.edf", "fif")
        assert "error" in result

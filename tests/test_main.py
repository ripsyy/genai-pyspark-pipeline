"""Tests for the Parquet pipeline entry point."""

from pathlib import Path

import pandas as pd
import pytest

import main


def test_main_writes_parquet_files_and_reports_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The entry point should save all datasets and print timing and file sizes."""
    datasets = {
        "customers": pd.DataFrame({"customer_id": ["C000001"]}),
        "products": pd.DataFrame({"product_id": ["P000001"]}),
        "orders": pd.DataFrame({"order_id": ["O000000001"]}),
    }

    def generate_small_datasets() -> dict[str, pd.DataFrame]:
        """Return small fixtures instead of creating the default-size datasets."""
        return datasets

    monkeypatch.setattr(
        main.SyntheticDataGenerator,
        "generate_all",
        staticmethod(generate_small_datasets),
    )
    monkeypatch.setattr(main.config, "RAW_DATA_DIR", tmp_path)

    main.main()

    output = capsys.readouterr().out
    for name, expected_frame in datasets.items():
        parquet_path = tmp_path / f"{name}.parquet"
        assert parquet_path.is_file()
        pd.testing.assert_frame_equal(pd.read_parquet(parquet_path), expected_frame)
        assert f"{name}:" in output
        assert f"{parquet_path.stat().st_size:,} bytes" in output
    assert "completed in" in output

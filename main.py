"""Generate e-commerce DataFrames and save them as Parquet files."""

import logging
from pathlib import Path
from time import perf_counter

import pandas as pd

from src import config
from src.data_generator import SyntheticDataGenerator

logger = logging.getLogger(__name__)


def save_parquet_files(
    datasets: dict[str, pd.DataFrame],
    output_dir: Path = config.RAW_DATA_DIR,
) -> dict[str, Path]:
    """Write each named DataFrame to a Parquet file and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    for name, dataframe in datasets.items():
        path = output_dir / f"{name}.parquet"
        logger.info("Saving %s rows to %s", name, path)
        dataframe.to_parquet(path, index=False)
        files[name] = path
    return files


def main() -> None:
    """Generate the default datasets, save them, and report elapsed time and sizes."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    started_at = perf_counter()

    try:
        datasets = SyntheticDataGenerator().generate_all()
        files = save_parquet_files(datasets, config.RAW_DATA_DIR)
        elapsed_seconds = perf_counter() - started_at

        print(f"Generation and Parquet export completed in {elapsed_seconds:.2f} seconds")
        for name, path in files.items():
            size_bytes = path.stat().st_size
            size_mib = size_bytes / (1024 * 1024)
            print(f"{name}: {path} ({size_mib:.2f} MiB, {size_bytes:,} bytes)")
    except (ImportError, OSError, ValueError):
        logger.exception("E-commerce data generation or Parquet export failed")
        raise


if __name__ == "__main__":
    main()

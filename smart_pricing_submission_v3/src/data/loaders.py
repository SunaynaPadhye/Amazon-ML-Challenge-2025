"""Data loading utilities for train/test splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

import pandas as pd


@dataclass
class TrainRecord:
    sample_id: int
    catalog_content: str
    image_path: Path
    price: float


@dataclass
class TestRecord:
    sample_id: int
    catalog_content: str
    image_path: Path


def read_train_csv(path: str | Path, chunksize: Optional[int] = None) -> Iterator[TrainRecord] | Iterable[pd.DataFrame]:
    csv_path = Path(path)
    if chunksize:
        for chunk in pd.read_csv(csv_path, chunksize=chunksize):
            yield chunk
    else:
        df = pd.read_csv(csv_path)
        for row in df.itertuples(index=False):
            yield TrainRecord(
                sample_id=int(row.sample_id),
                catalog_content=str(row.catalog_content),
                image_path=Path(row.image_path),
                price=float(row.price),
            )


def read_test_csv(path: str | Path, chunksize: Optional[int] = None) -> Iterator[TestRecord] | Iterable[pd.DataFrame]:
    csv_path = Path(path)
    if chunksize:
        for chunk in pd.read_csv(csv_path, chunksize=chunksize):
            yield chunk
    else:
        df = pd.read_csv(csv_path)
        for row in df.itertuples(index=False):
            yield TestRecord(
                sample_id=int(row.sample_id),
                catalog_content=str(row.catalog_content),
                image_path=Path(row.image_path),
            )


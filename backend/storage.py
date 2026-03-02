from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from filelock import FileLock


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_parquet_safe(path: Path, lock_path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    with FileLock(str(lock_path)):
        return pd.read_parquet(path)


def write_parquet_safe(df: pd.DataFrame, path: Path, lock_path: Path) -> None:
    ensure_dir(path.parent)
    with FileLock(str(lock_path)):
        df.to_parquet(path, index=False)


def append_and_dedupe(
    existing: pd.DataFrame,
    incoming: pd.DataFrame,
    *,
    id_col: str,
    rolling_max_rows: int,
    sort_time_col: Optional[str] = None,
) -> pd.DataFrame:
    if existing.empty:
        combined = incoming.copy()
    else:
        combined = pd.concat([existing, incoming], ignore_index=True)

    if id_col in combined.columns:
        combined = combined.drop_duplicates(subset=[id_col], keep="last")

    if sort_time_col and sort_time_col in combined.columns:
        combined = combined.sort_values(sort_time_col, ascending=True)

    if rolling_max_rows and len(combined) > rolling_max_rows:
        combined = combined.iloc[-rolling_max_rows:].reset_index(drop=True)
    else:
        combined = combined.reset_index(drop=True)

    return combined

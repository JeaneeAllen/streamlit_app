from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Settings:
    # Polling interval n (seconds). Trainer runs every 10n seconds.
    n_seconds: int = 10

    # Stable demo feed:
    usgs_feed_url: str = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson"

    # Rolling window size (prevents unbounded growth)
    rolling_max_rows: int = 2000

    # Classification target: 1 if mag >= threshold else 0
    mag_threshold: float = 4.0

    # Paths
    root: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = root / "data"
    models_dir: Path = root / "models"

    live_parquet: Path = data_dir / "live.parquet"
    preds_parquet: Path = data_dir / "preds.parquet"
    model_path: Path = models_dir / "model.joblib"

    # File locks (avoid readers seeing partial writes)
    live_lock: Path = data_dir / "live.lock"
    preds_lock: Path = data_dir / "preds.lock"
    model_lock: Path = models_dir / "model.lock"

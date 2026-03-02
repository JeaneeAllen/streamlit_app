from __future__ import annotations

from datetime import datetime, timezone
import traceback
import requests
import pandas as pd
import joblib
from filelock import FileLock

from backend.config import Settings
from backend.features import parse_usgs_geojson, make_xy
from backend.model import new_model, partial_update, predict_proba_1, ModelBundle
from backend.storage import ensure_dir, read_parquet_safe, write_parquet_safe, append_and_dedupe


def fetch_usgs(url: str, timeout: int = 20) -> dict:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def ingest_once(settings: Settings) -> None:
    """Fetches USGS feed once and appends to live.parquet."""
    try:
        ensure_dir(settings.data_dir)
        payload = fetch_usgs(settings.usgs_feed_url)
        incoming = parse_usgs_geojson(payload)

        if incoming.empty:
            print("[ingest] No features returned (feed may be quiet).")
            return

        existing = read_parquet_safe(settings.live_parquet, settings.live_lock)
        combined = append_and_dedupe(
            existing,
            incoming,
            id_col="event_id",
            rolling_max_rows=settings.rolling_max_rows,
            sort_time_col="time",
        )

        combined["ingested_at"] = datetime.now(timezone.utc)
        write_parquet_safe(combined, settings.live_parquet, settings.live_lock)
        print(f"[ingest] Added={len(incoming)} Total={len(combined)}")

    except Exception as e:
        print("[ingest] ERROR:", repr(e))
        print(traceback.format_exc())


def _load_or_init_model(settings: Settings) -> ModelBundle:
    ensure_dir(settings.models_dir)
    if settings.model_path.exists():
        try:
            with FileLock(str(settings.model_lock)):
                obj = joblib.load(settings.model_path)
            # If an old model (pipeline-based) is loaded, it won't have scaler/clf the right way.
            if not hasattr(obj, "scaler") or not hasattr(obj, "clf"):
                print("[train] Found incompatible saved model. Reinitializing.")
                return new_model()
            return obj
        except Exception as e:
            print("[train] Could not load saved model. Reinitializing.", repr(e))
            return new_model()
    return new_model()


def _save_model(settings: Settings, bundle: ModelBundle) -> None:
    ensure_dir(settings.models_dir)
    with FileLock(str(settings.model_lock)):
        joblib.dump(bundle, settings.model_path)


def train_once(settings: Settings) -> None:
    """Reads live.parquet, updates model, writes preds.parquet and overwrites model."""
    try:
        ensure_dir(settings.data_dir)
        ensure_dir(settings.models_dir)

        live = read_parquet_safe(settings.live_parquet, settings.live_lock)
        if live.empty or len(live) < 20:
            print("[train] Not enough data yet (need ~20 rows).")
            return

        bundle = _load_or_init_model(settings)

        X, y, usable = make_xy(live, settings.mag_threshold)
        if len(y) == 0:
            print("[train] No rows with non-null magnitude for training.")
            return

        bundle = partial_update(bundle, X, y)
        _save_model(settings, bundle)

        # Predict on last 50 usable rows for UI
        tail = usable.tail(50).copy()
        X_tail, y_tail, _ = make_xy(tail, settings.mag_threshold)

        if len(y_tail) > 0:
            p1 = predict_proba_1(bundle, X_tail)
            # tail may include extra rows if make_xy dropped mags; align to last len(p1)
            tail2 = tail.dropna(subset=["mag"]).tail(len(p1)).copy()
            tail2["p_mag_ge_threshold"] = p1
            tail2["pred_label"] = (tail2["p_mag_ge_threshold"] >= 0.5).astype("int64")
            tail2["true_label"] = y_tail.astype("int64")
            tail2["correct"] = (tail2["pred_label"] == tail2["true_label"]).astype("int64")
            tail2["trained_at"] = datetime.now(timezone.utc)
            tail2["model_updates"] = bundle.n_updates
            tail2["samples_seen"] = bundle.n_samples_seen

            write_parquet_safe(tail2, settings.preds_parquet, settings.preds_lock)

        print(f"[train] Updated model. updates={bundle.n_updates} samples_seen={bundle.n_samples_seen}")

    except Exception as e:
        print("[train] ERROR:", repr(e))
        print(traceback.format_exc())

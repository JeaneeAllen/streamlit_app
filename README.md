# Real-time Earthquake ML (No Kafka) — APScheduler + Streamlit

## What this is
A real-time-ish system that:
- polls the USGS earthquake GeoJSON feed every **n seconds**
- stores the ingested data in a rolling dataset (`data/live.parquet`)
- updates an **online / incremental** model every **10n seconds** using `partial_fit()`
- overwrites the saved model artifact (`models/model.joblib`)
- writes recent predictions for the UI (`data/preds.parquet`)
- displays both data + predictions in a Streamlit app

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # mac/linux
# .venv\Scripts\activate  # windows
pip install -r requirements.txt
```

## Run (2 terminals)
Terminal A — backend scheduler:
```bash
python -m backend.runner
```

Terminal B — Streamlit UI:
```bash
streamlit run app/streamlit_app.py
```

## Config
Edit `backend/config.py`:
- `n_seconds` (polling interval)
- `usgs_feed_url` (ex: all_day vs all_hour)
- `rolling_max_rows`
- `mag_threshold` (classification label)

## Notebook (optional)
`notebooks/exploration.ipynb` shows:
- fetching/parsing the API
- feature engineering
- baseline training
- simulated incremental updates

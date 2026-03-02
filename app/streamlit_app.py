from __future__ import annotations

from datetime import datetime
import pandas as pd
import streamlit as st

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import Settings
from backend.storage import read_parquet_safe

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None


st.set_page_config(page_title="Real-time Quake ML (APScheduler)", layout="wide")
settings = Settings()

st.title("Real-time Earthquake Data Prediction using API and Streamlit")

with st.sidebar:
    st.subheader("Controls")
    refresh_seconds = st.slider("Auto-refresh (seconds)", 1, 15, 3)
    show_rows = st.slider("Rows to show", 10, 200, 50)
    st.caption("Backend runs in a separate process: `python -m backend.runner`")

if st_autorefresh is not None:
    st_autorefresh(interval=refresh_seconds * 1000, key="refresh")
else:
    st.info("Optional: install streamlit-autorefresh for automatic refresh. Otherwise use the button below.")
    if st.button("Refresh now"):
        st.rerun()

live = read_parquet_safe(settings.live_parquet, settings.live_lock)
preds = read_parquet_safe(settings.preds_parquet, settings.preds_lock)

st.write(f"Last UI render: **{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}**")
c1, c2, c3 = st.columns(3)
c1.metric("Live rows", f"{len(live)}")
c2.metric("Prediction rows", f"{len(preds)}")
c3.metric("Threshold", f"mag ≥ {settings.mag_threshold}")

left, right = st.columns([1, 1])

with left:
    st.subheader("Incoming data (latest)")
    if live.empty:
        st.warning("No data yet. Start backend runner.")
    else:
        show = live.sort_values("time", ascending=False).head(show_rows)
        st.dataframe(
            show[["time", "event_id", "place", "mag", "depth_km", "lat", "lon", "felt", "tsunami"]],
            use_container_width=True,
            hide_index=True,
        )

with right:
    st.subheader("Predictions (latest)")
    if preds.empty:
        st.warning("No predictions yet. Wait for trainer job (every 10n seconds).")
    else:
        showp = preds.sort_values("time", ascending=False).head(show_rows).copy()
        if "correct" in showp.columns and len(showp) > 0:
            st.metric("Tail accuracy (shown)", f"{float(showp['correct'].mean()):.3f}")

        st.dataframe(
            showp[
                [
                    "time",
                    "event_id",
                    "place",
                    "mag",
                    "p_mag_ge_threshold",
                    "pred_label",
                    "true_label",
                    "depth_km",
                    "lat",
                    "lon",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.line_chart(showp.set_index("time")[["p_mag_ge_threshold"]], height=220)

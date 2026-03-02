from __future__ import annotations

import time
import signal
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from backend.config import Settings
from backend.services import ingest_once, train_once


def main() -> None:
    settings = Settings()
    n = settings.n_seconds
    train_every = 10 * n

    scheduler = BackgroundScheduler(timezone="UTC")

    # Ingest every n seconds
    scheduler.add_job(
        ingest_once,
        trigger=IntervalTrigger(seconds=n),
        args=[settings],
        id="ingest",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=n,
    )

    # Train every 10n seconds
    scheduler.add_job(
        train_once,
        trigger=IntervalTrigger(seconds=train_every),
        args=[settings],
        id="train",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=train_every,
    )

    print(f"[runner] Starting APScheduler. ingest every {n}s, train every {train_every}s.")
    scheduler.start()

    # Keep process alive without busy looping
    stop = {"flag": False}

    def _handle(sig, frame):
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)

    try:
        while not stop["flag"]:
            time.sleep(1)
    finally:
        scheduler.shutdown(wait=True)
        print("[runner] Stopped.")


if __name__ == "__main__":
    main()

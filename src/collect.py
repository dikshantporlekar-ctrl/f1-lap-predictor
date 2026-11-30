"""Download race laps from FastF1 and save them to one file."""
from pathlib import Path

import fastf1
import pandas as pd

CACHE_DIR = Path("data/cache")
RAW_PATH = Path("data/raw/laps.parquet")


def load_race(year, event_name):
    """Download one race and return its laps, with the year and race name added."""
    session = fastf1.get_session(year, event_name, "R")
    session.load(telemetry=False, weather=False, messages=False)
    laps = session.laps.copy()
    laps["Year"] = year
    laps["Event"] = event_name
    return laps

def collect_all(seasons=(2024, 2025)):
    """Download every race in the given seasons and save them to one file."""
    fastf1.Cache.enable_cache(str(CACHE_DIR))
    frames = []
    for year in seasons:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for event_name in schedule["EventName"]:
            try:
                frames.append(load_race(year, event_name))
                print(f"OK   {year} {event_name}")
            except Exception as exc:
                print(f"SKIP {year} {event_name}: {exc}")

    all_laps = pd.concat(frames, ignore_index=True)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_laps.to_parquet(RAW_PATH, index=False)
    print(f"Saved {len(all_laps)} laps to {RAW_PATH}")
    return all_laps


if __name__ == "__main__":
    collect_all()
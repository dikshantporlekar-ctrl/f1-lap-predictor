"""Clean raw FastF1 laps and build the modelling dataset.

Sector times and speed trap are deliberately excluded: they are only known
after a lap is driven, so using them would be data leakage.
"""
import pandas as pd

FEATURES = ["TyreAge", "LapNumber", "LapsRemaining", "Compound", "Driver", "Team", "Event"]
TARGET = "LapTimeSec"

def build_dataset(laps):
    """Keep only clean, green-flag laps that were not pit laps."""
    df = laps[
        laps["IsAccurate"]
        & laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
        & laps["LapTime"].notna()
        & (laps["TrackStatus"] == "1")
    ].copy()
    return df

def add_features(df):
    """Create the model's input columns from the cleaned laps."""
    df = df.copy()

    # Target: lap time converted from a time object to seconds
    df[TARGET] = df["LapTime"].dt.total_seconds()

    # FastF1 calls tyre age TyreLife; we use a clearer name
    df["TyreAge"] = df["TyreLife"]

    # Laps with no recorded compound are labelled, not dropped
    df["Compound"] = df["Compound"].fillna("UNKNOWN")

    # Laps left in each race: the race's highest lap number minus the current one
    max_lap = df.groupby(["Year", "Event"])["LapNumber"].transform("max")
    df["LapsRemaining"] = max_lap - df["LapNumber"]

    # Drop rows still missing a value the model needs
    df = df.dropna(subset=["TyreAge", "LapNumber", "Driver", "Team"])

    return df

def remove_outliers(df):
    """Drop laps far slower or faster than normal for their own race."""
    event_median = df.groupby("Event")[TARGET].transform("median")
    keep = (df[TARGET] > event_median * 0.9) & (df[TARGET] < event_median * 1.25)
    return df[keep]


def prepare_dataset(laps):
    """Run every cleaning step and return the final model table."""
    df = build_dataset(laps)
    df = add_features(df)
    df = remove_outliers(df)
    return df[FEATURES + [TARGET, "Year"]].reset_index(drop=True)
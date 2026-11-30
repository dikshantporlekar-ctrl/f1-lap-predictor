"""Create analysis charts for the README: tyre degradation by compound."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.features import prepare_dataset

RAW_PATH = Path("data/raw/laps.parquet")
OUT_PATH = Path("notebooks/degradation.png")


def plot_degradation():
    """Plot the average lap time for each tyre age, one line per compound."""
    data = prepare_dataset(pd.read_parquet(RAW_PATH))
    curve = (
        data[data["Compound"].isin(["SOFT", "MEDIUM", "HARD"])]
        .groupby(["Compound", "TyreAge"])["LapTimeSec"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    for compound, group in curve.groupby("Compound"):
        ax.plot(group["TyreAge"], group["LapTimeSec"], marker="o", label=compound)
    ax.set_xlabel("Tyre age (laps)")
    ax.set_ylabel("Average lap time (s)")
    ax.set_title("Tyre degradation by compound")
    ax.legend()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved chart to {OUT_PATH}")
    plt.show()


if __name__ == "__main__":
    plot_degradation()
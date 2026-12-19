"""Sensor lists and trend features for FD001."""
import pandas as pd

ALL_SENSORS = [f"s{i}" for i in range(1, 22)]

# Flat in FD001: inlet conditions and demand settings at a single flight condition
CONSTANT_SENSORS = ["set3", "s1", "s5", "s6", "s10", "s16", "s18", "s19"]

# The 14 sensors that change as the compressor wears
USEFUL_SENSORS = [s for s in ALL_SENSORS if s not in CONSTANT_SENSORS]

# Core speed (s9, s14) behaves differently from engine to engine,
# so the baseline leaves it out; the boosting experiment tests it again
BASELINE_SENSORS = [s for s in USEFUL_SENSORS if s not in ["s9", "s14"]]


def add_trends(df: pd.DataFrame, cols: list[str], window: int = 10) -> pd.DataFrame:
    """Add a rolling mean and a rolling slope for each sensor, per engine.

    Only past cycles are used (rolling looks backwards), so there is no
    leakage from the future. The slope is the average change per cycle
    over the window.
    """
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")
    for c in cols:
        df[f"{c}_mean{window}"] = g[c].transform(lambda x: x.rolling(window, min_periods=1).mean())
        df[f"{c}_slope{window}"] = (
            g[c].transform(lambda x: x.diff().rolling(window, min_periods=1).mean()).fillna(0)
        )
    return df


def feature_columns(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Raw sensors plus their trend columns, in table order."""
    return [c for c in df.columns if c in cols or "_mean" in c or "_slope" in c]


def last_cycle(df: pd.DataFrame) -> pd.DataFrame:
    """The last recorded cycle of each engine: the row the test set is scored on."""
    return df.groupby("unit").last().reset_index()

"""Load the NASA C-MAPSS FD001 data and add remaining useful life (RUL).

FD001: 100 training engines run to failure, 100 test engines that stop
before failure, one operating condition, one fault mode (HPC degradation).
"""
from pathlib import Path

import pandas as pd

# data/ sits one level above src/
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# The raw files have no header: engine id, cycle, 3 operating settings, 21 sensors
COLUMNS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]

# Early in life the sensors look the same whatever the true RUL is,
# so anything above this is treated as "healthy" for training
RUL_CAP = 125


def _read(name: str) -> pd.DataFrame:
    """Read one space-separated FD001 file and name its columns."""
    return pd.read_csv(DATA_DIR / name, sep=r"\s+", header=None, names=COLUMNS)


def load_fd001():
    """Return train, test and the true RUL of each test engine.

    train gets two extra columns:
      RUL         cycles left before failure (last cycle minus current cycle)
      RUL_capped  the same, capped at RUL_CAP
    """
    train = _read("train_FD001.txt")
    test = _read("test_FD001.txt")

    rul = pd.read_csv(DATA_DIR / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])
    rul["unit"] = range(1, len(rul) + 1)  # row n belongs to test engine n

    train["RUL"] = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    train["RUL_capped"] = train["RUL"].clip(upper=RUL_CAP)
    return train, test, rul

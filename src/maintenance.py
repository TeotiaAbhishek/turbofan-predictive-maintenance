"""Compare maintenance rules on engines whose whole life is known.

Costs are in relative units: a planned overhaul costs C_PLAN and an
unplanned failure costs C_FAIL. The score is cost per 1,000 cycles flown,
so a rule that overhauls too early is penalised for the life it throws away.
"""
import numpy as np
import pandas as pd

C_PLAN = 1    # planned overhaul
C_FAIL = 10   # assumption: a failure costs 10x a planned overhaul


def predictive_rule(df: pd.DataFrame, threshold: int, pred_col: str = "pred") -> dict:
    """Overhaul the first time predicted RUL drops below `threshold`.

    df must hold every cycle of each engine plus an out-of-fold prediction.
    If the rule never fires before the last cycle, the engine fails.
    """
    lives = df.groupby("unit")["cycle"].max()
    cost = used = fails = wasted = 0
    for unit, d in df.groupby("unit"):
        hit = d[d[pred_col] < threshold]
        if len(hit) and hit["cycle"].iloc[0] < lives[unit]:
            stop = hit["cycle"].iloc[0]
            cost += C_PLAN
            wasted += lives[unit] - stop   # life thrown away by stopping early
        else:
            stop = lives[unit]
            cost += C_FAIL
            fails += 1
        used += stop
    n = len(lives)
    return {
        "rule": f"predicted RUL < {threshold}",
        "failures": fails,
        "avg_wasted": round(wasted / n, 1),
        "cost_per_1000_cycles": round(1000 * cost / used, 2),
    }


def fixed_rule(lives: pd.Series, interval: int) -> dict:
    """Overhaul every engine at `interval` cycles; shorter-lived engines fail first."""
    fails = int((lives <= interval).sum())
    used = np.minimum(lives, interval).sum()
    cost = fails * C_FAIL + (len(lives) - fails) * C_PLAN
    return {
        "rule": f"every {interval} cycles",
        "failures": fails,
        "avg_wasted": round((lives - interval).clip(lower=0).mean(), 1),
        "cost_per_1000_cycles": round(1000 * cost / used, 2),
    }


def run_to_failure(lives: pd.Series) -> dict:
    """Never overhaul: every engine fails."""
    return {
        "rule": "run to failure",
        "failures": len(lives),
        "avg_wasted": 0.0,
        "cost_per_1000_cycles": round(1000 * len(lives) * C_FAIL / lives.sum(), 2),
    }

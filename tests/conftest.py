from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def pilot_csv(tmp_path: Path) -> Path:
    n_days = 520
    dates = pd.date_range("2018-01-01", periods=n_days, freq="D")
    t = np.arange(n_days, dtype=float)
    co2 = 405.0 + 0.01 * t + 1.8 * np.sin(t / 5.0) + 0.6 * np.sin(t / 17.0)
    frame = pd.DataFrame(
        {
            "timestamp": dates,
            "station_id": "TEST",
            "co2": co2,
            "valid_hours": 24,
            "is_imputed": False,
        }
    )
    frame.loc[210, "is_imputed"] = True
    path = tmp_path / "pilot.csv"
    frame.to_csv(path, index=False)
    return path


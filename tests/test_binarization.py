from __future__ import annotations

import numpy as np
import pandas as pd

from co2_rashomon.binarization import TrainingQuantileBinarizer


def test_quantiles_are_fitted_on_training_only_and_output_is_binary() -> None:
    train = pd.DataFrame(
        {
            "continuous": np.arange(10, dtype=float),
            "binary": [0, 1] * 5,
            "duplicate_binary": [0, 1] * 5,
        }
    )
    test = pd.DataFrame(
        {
            "continuous": [1_000.0, 2_000.0],
            "binary": [0, 1],
            "duplicate_binary": [0, 1],
        }
    )
    binarizer = TrainingQuantileBinarizer((0.2, 0.8))
    train_binary = binarizer.fit_transform(train)
    test_binary = binarizer.transform(test)

    thresholds = [
        item["threshold"]
        for item in binarizer.manifest()["features"]
        if item["threshold"] is not None
    ]
    assert max(thresholds) < 10
    assert set(np.unique(train_binary.to_numpy())).issubset({0, 1})
    assert set(np.unique(test_binary.to_numpy())).issubset({0, 1})
    assert any("duplicate_of" in item["reason"] for item in binarizer.manifest()["removed"])


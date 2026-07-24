from __future__ import annotations

import numpy as np
import pandas as pd

from co2_rashomon.instability import functional_deduplicate, point_instability


def test_functional_deduplication_and_point_metrics() -> None:
    train = np.array([[0, 1], [0, 1], [1, 1]], dtype=np.uint8)
    validation = np.array([[1], [1], [0]], dtype=np.uint8)
    deduplicated = functional_deduplicate(train, validation)
    assert deduplicated.representative_indices == (0, 2)
    assert deduplicated.group_sizes == (2, 1)
    assert deduplicated.groups == ((0, 1), (2,))

    test_predictions = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    truth = pd.Series([0, 1], dtype=np.uint8)
    points = point_instability(
        test_predictions,
        truth,
        threshold=0.5,
        timestamps=pd.date_range("2022-01-01", periods=2),
    )
    assert np.allclose(points["p_increase"], 0.5)
    assert np.allclose(points["instability"], 1.0)
    assert points["is_unstable"].all()
    assert np.allclose(points["correct_model_ratio"], 0.5)

    unanimous = point_instability(
        np.array([[1, 0], [1, 0]], dtype=np.uint8),
        truth,
        threshold=0.5,
        timestamps=pd.date_range("2022-01-01", periods=2),
    )
    assert np.allclose(unanimous["instability"], 0.0)
    assert unanimous["unanimous"].all()

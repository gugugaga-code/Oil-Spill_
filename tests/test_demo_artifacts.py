import numpy as np
import pytest
from rasterio.transform import Affine, from_origin

from team1_detection.demo_artifacts import _has_valid_georeferencing, _metrics


def test_metrics_ignore_invalid_pixels() -> None:
    prediction = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    target = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    valid = np.array([[True, False], [True, True]])

    assert _metrics(prediction, target, valid) == pytest.approx(
        {
            "true_positive": 1,
            "false_positive": 0,
            "false_negative": 1,
            "dice": 2 / 3,
            "iou": 0.5,
            "precision": 1.0,
            "recall": 0.5,
        }
    )


def test_georeferencing_requires_crs_and_nonidentity_transform() -> None:
    transform = from_origin(74.0, 13.0, 0.001, 0.001)

    assert _has_valid_georeferencing("EPSG:4326", transform)
    assert not _has_valid_georeferencing(None, transform)
    assert not _has_valid_georeferencing("EPSG:4326", Affine.identity())

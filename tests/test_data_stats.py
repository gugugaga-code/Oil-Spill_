from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from team1_detection.data_stats import compute_data_statistics
from team1_detection.dataset import RasterPair


def write_image(path: Path, band_1: np.ndarray, band_2: np.ndarray) -> None:
    values = np.stack((band_1, band_2)).astype(np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[2],
        height=values.shape[1],
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(74.0, 13.0, 0.001, 0.001),
    ) as destination:
        destination.write(values)


def test_exact_statistics_keep_bands_separate(tmp_path: Path) -> None:
    path = tmp_path / "image.tif"
    band_1 = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    band_2 = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    write_image(path, band_1, band_2)

    report = compute_data_statistics([path], samples_per_image=4, rows_per_window=1)
    first = report["global"]["band_1"]
    second = report["global"]["band_2"]

    assert first["finite_count"] == 4
    assert first["zero_count"] == 1
    assert first["minimum"] == 0.0
    assert first["maximum"] == 3.0
    assert first["mean"] == pytest.approx(1.5)
    assert first["standard_deviation"] == pytest.approx(np.std(band_1))
    assert second["minimum"] == 10.0
    assert second["maximum"] == 40.0
    assert second["mean"] == pytest.approx(25.0)
    assert second["standard_deviation"] == pytest.approx(np.std(band_2))


def test_nonfinite_and_zero_counts(tmp_path: Path) -> None:
    path = tmp_path / "nonfinite.tif"
    band_1 = np.array([[np.nan, np.inf], [-np.inf, 0.0]], dtype=np.float32)
    band_2 = np.array([[0.0, 0.0], [5.0, -5.0]], dtype=np.float32)
    write_image(path, band_1, band_2)

    report = compute_data_statistics([path], samples_per_image=4)
    first = report["global"]["band_1"]
    second = report["global"]["band_2"]

    assert first["finite_count"] == 1
    assert first["nan_count"] == 1
    assert first["pos_inf_count"] == 1
    assert first["neg_inf_count"] == 1
    assert first["zero_count"] == 1
    assert second["finite_count"] == 4
    assert second["nan_count"] == 0
    assert second["pos_inf_count"] == 0
    assert second["neg_inf_count"] == 0
    assert second["zero_count"] == 2


def test_percentile_sampling_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "sampled.tif"
    band_1 = np.arange(100, dtype=np.float32).reshape(10, 10)
    band_2 = (band_1 * -2.0) + 3.0
    write_image(path, band_1, band_2)

    first = compute_data_statistics([path], samples_per_image=12, seed=91)
    second = compute_data_statistics([path], samples_per_image=12, seed=91)
    different_seed = compute_data_statistics([path], samples_per_image=12, seed=92)

    assert first["global"]["band_1"]["percentiles"] == second["global"]["band_1"]["percentiles"]
    assert first["global"]["band_2"]["percentiles"] == second["global"]["band_2"]["percentiles"]
    assert first["global"]["band_1"]["percentiles"] != different_seed["global"]["band_1"]["percentiles"]


def test_category_statistics_from_raster_pairs(tmp_path: Path) -> None:
    oil_path = tmp_path / "oil.tif"
    no_oil_path = tmp_path / "no_oil.tif"
    write_image(oil_path, np.ones((2, 2)), np.full((2, 2), 2.0))
    write_image(no_oil_path, np.full((2, 2), 3.0), np.full((2, 2), 4.0))
    pairs = [
        RasterPair("Oil", "00000", oil_path, tmp_path / "unused-oil-mask.tif"),
        RasterPair("No oil", "00000", no_oil_path, tmp_path / "unused-no-oil-mask.tif"),
    ]

    report = compute_data_statistics(
        pairs, by_category=True, samples_per_image=4
    )

    assert report["global"]["band_1"]["mean"] == pytest.approx(2.0)
    assert report["categories"]["Oil"]["band_1"]["mean"] == 1.0
    assert report["categories"]["No oil"]["band_2"]["mean"] == 4.0

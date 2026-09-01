from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from rasterio.transform import from_origin

from team1_detection.dataset import (
    PairDiscoverySpec,
    RasterPair,
    SarTileDataset,
    discover_pairs,
    filter_tileable_pairs,
)


TRANSFORM = from_origin(74.0, 13.0, 0.001, 0.001)


def write_pair(
    root: Path,
    category: str,
    *,
    sample_id: str = "00000",
    width: int = 256,
    height: int = 256,
    image_count: int = 2,
    mask_width: int | None = None,
    mask_height: int | None = None,
    image: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> tuple[Path, Path]:
    image_dir = root / "Images" / category
    mask_dir = root / "Mask" / category
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"{sample_id}.tif"
    mask_path = mask_dir / f"{sample_id}_segmentation.tif"

    if image is None:
        image = np.zeros((image_count, height, width), dtype=np.float32)
    with rasterio.open(
        image_path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=image_count,
        dtype="float32",
        crs="EPSG:4326",
        transform=TRANSFORM,
    ) as destination:
        destination.write(image)

    actual_mask_width = mask_width if mask_width is not None else width
    actual_mask_height = mask_height if mask_height is not None else height
    if mask is None:
        mask = np.zeros((actual_mask_height, actual_mask_width), dtype=np.uint8)
    with rasterio.open(
        mask_path,
        "w",
        driver="GTiff",
        width=actual_mask_width,
        height=actual_mask_height,
        count=1,
        dtype="uint8",
    ) as destination:
        destination.write(mask, 1)

    return image_path, mask_path


def test_discover_pairs_across_categories(tmp_path: Path) -> None:
    for category in ("Oil", "Lookalike", "No oil"):
        write_pair(tmp_path, category)

    pairs = discover_pairs(tmp_path)

    assert [pair.category for pair in pairs] == ["Oil", "Lookalike", "No oil"]
    assert all(pair.sample_id == "00000" for pair in pairs)
    assert all(pair.mask_path.name == "00000_segmentation.tif" for pair in pairs)


def test_discover_pairs_with_separate_train_val_directories(tmp_path: Path) -> None:
    image_dir = tmp_path / "oil-images-archive" / "Oil"
    mask_dir = tmp_path / "oil-masks-archive" / "Mask_oil"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    (image_dir / "00000.tif").touch()
    (mask_dir / "00000.tif").touch()
    spec = PairDiscoverySpec(
        category="Oil",
        image_dir=Path("oil-images-archive") / "Oil",
        mask_dir=Path("oil-masks-archive") / "Mask_oil",
        mask_suffix="",
    )

    pairs = discover_pairs(tmp_path, specs=(spec,))

    assert len(pairs) == 1
    assert pairs[0].category == "Oil"
    assert pairs[0].sample_id == "00000"
    assert pairs[0].image_path == image_dir / "00000.tif"
    assert pairs[0].mask_path == mask_dir / "00000.tif"


def test_same_sample_id_in_multiple_categories_does_not_collide(
    tmp_path: Path,
) -> None:
    for category in ("Oil", "Lookalike", "No oil"):
        write_pair(tmp_path, category, sample_id="00000")

    pairs = discover_pairs(tmp_path)

    assert {(pair.category, pair.sample_id) for pair in pairs} == {
        ("Oil", "00000"),
        ("Lookalike", "00000"),
        ("No oil", "00000"),
    }


def test_discover_pairs_rejects_missing_mask(tmp_path: Path) -> None:
    image_dir = tmp_path / "Images" / "Oil"
    (tmp_path / "Mask" / "Oil").mkdir(parents=True)
    image_dir.mkdir(parents=True)
    (image_dir / "00000.tif").touch()

    with pytest.raises(FileNotFoundError, match="Mask not found"):
        discover_pairs(tmp_path, categories=("Oil",))


def test_discover_pairs_rejects_orphan_mask(tmp_path: Path) -> None:
    write_pair(tmp_path, "Oil")
    orphan_path = tmp_path / "Mask" / "Oil" / "99999_segmentation.tif"
    orphan_path.touch()

    with pytest.raises(ValueError, match="Orphan mask"):
        discover_pairs(tmp_path, categories=("Oil",))


def test_discover_pairs_rejects_duplicate_identity(tmp_path: Path) -> None:
    write_pair(tmp_path, "Oil")
    spec = PairDiscoverySpec(
        category="Oil",
        image_dir=Path("Images") / "Oil",
        mask_dir=Path("Mask") / "Oil",
    )

    with pytest.raises(ValueError, match="Duplicate pair identity"):
        discover_pairs(tmp_path, specs=(spec, spec))


def test_dataset_requires_two_image_bands(tmp_path: Path) -> None:
    write_pair(tmp_path, "Oil", image_count=1)
    pairs = discover_pairs(tmp_path, categories=("Oil",))

    with pytest.raises(ValueError, match="exactly 2 bands"):
        SarTileDataset(pairs)


def test_dataset_rejects_dimension_mismatch(tmp_path: Path) -> None:
    write_pair(tmp_path, "Oil", mask_width=128)
    pairs = discover_pairs(tmp_path, categories=("Oil",))

    with pytest.raises(ValueError, match="dimensions differ"):
        SarTileDataset(pairs)


def test_2048_image_produces_64_tiles(tmp_path: Path) -> None:
    write_pair(tmp_path, "Oil", width=2048, height=2048)
    pairs = discover_pairs(tmp_path, categories=("Oil",))

    dataset = SarTileDataset(pairs)

    assert len(dataset) == 64
    assert dataset.tiles[0].row_off == 0
    assert dataset.tiles[0].col_off == 0
    assert dataset.tiles[-1].row_off == 1792
    assert dataset.tiles[-1].col_off == 1792


def test_tile_tensor_shapes_and_dtypes(tmp_path: Path) -> None:
    image = np.stack(
        [
            np.full((256, 256), -12.5, dtype=np.float32),
            np.full((256, 256), -20.25, dtype=np.float32),
        ]
    )
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[10:20, 30:40] = 1
    write_pair(tmp_path, "Oil", image=image, mask=mask)
    dataset = SarTileDataset(discover_pairs(tmp_path, categories=("Oil",)))

    sample = dataset[0]

    assert sample["image"].shape == (2, 256, 256)
    assert sample["image"].dtype == torch.float32
    assert sample["mask"].shape == (1, 256, 256)
    assert sample["mask"].dtype == torch.float32
    assert sample["image"][0, 0, 0].item() == pytest.approx(-12.5)
    assert sample["image"][1, 0, 0].item() == pytest.approx(-20.25)


def test_image_and_mask_windows_are_identically_aligned(tmp_path: Path) -> None:
    image = np.zeros((2, 512, 512), dtype=np.float32)
    mask = np.zeros((512, 512), dtype=np.uint8)
    image[0, 256:512, 0:256] = -7.0
    image[1, 256:512, 0:256] = -17.0
    mask[256:512, 0:256] = 1
    write_pair(tmp_path, "Oil", width=512, height=512, image=image, mask=mask)
    dataset = SarTileDataset(discover_pairs(tmp_path, categories=("Oil",)))

    sample = dataset[2]

    assert sample["row_off"] == 256
    assert sample["col_off"] == 0
    assert torch.all(sample["image"][0] == -7.0)
    assert torch.all(sample["image"][1] == -17.0)
    assert torch.all(sample["mask"] == 1.0)


def test_empty_mask_is_accepted(tmp_path: Path) -> None:
    write_pair(tmp_path, "Lookalike")
    dataset = SarTileDataset(discover_pairs(tmp_path, categories=("Lookalike",)))

    sample = dataset[0]

    assert torch.count_nonzero(sample["mask"]).item() == 0


def test_nonbinary_mask_is_rejected(tmp_path: Path) -> None:
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[0, 0] = 2
    write_pair(tmp_path, "Oil", mask=mask)
    dataset = SarTileDataset(discover_pairs(tmp_path, categories=("Oil",)))

    with pytest.raises(ValueError, match="outside 0/1"):
        dataset[0]


def test_geospatial_metadata_and_tile_transform_are_preserved(tmp_path: Path) -> None:
    image_path, mask_path = write_pair(
        tmp_path, "Oil", width=512, height=512, sample_id="00042"
    )
    dataset = SarTileDataset(discover_pairs(tmp_path, categories=("Oil",)))

    sample = dataset[3]

    assert sample["category"] == "Oil"
    assert sample["sample_id"] == "00042"
    assert sample["image_path"] == str(image_path)
    assert sample["mask_path"] == str(mask_path)
    assert sample["row_off"] == 256
    assert sample["col_off"] == 256
    assert sample["source_height"] == 512
    assert sample["source_width"] == 512
    assert sample["source_crs"] == "EPSG:4326"
    assert sample["source_transform"] == pytest.approx(
        (0.001, 0.0, 74.0, 0.0, -0.001, 13.0)
    )
    assert sample["tile_transform"] == pytest.approx(
        (0.001, 0.0, 74.256, 0.0, -0.001, 12.744)
    )


def test_non_tileable_pairs_are_explicitly_reported(tmp_path: Path) -> None:
    tileable_image, tileable_mask = write_pair(
        tmp_path, "Lookalike", sample_id="00000"
    )
    irregular_image, irregular_mask = write_pair(
        tmp_path,
        "Lookalike",
        sample_id="00140",
        width=256,
        height=300,
    )
    pairs = [
        RasterPair("Lookalike", "00000", tileable_image, tileable_mask),
        RasterPair("Lookalike", "00140", irregular_image, irregular_mask),
    ]

    selection = filter_tileable_pairs(pairs)

    assert selection.included == (pairs[0],)
    assert len(selection.excluded) == 1
    assert selection.excluded[0].pair == pairs[1]
    assert selection.excluded[0].width == 256
    assert selection.excluded[0].height == 300
    assert "not divisible" in selection.excluded[0].reason

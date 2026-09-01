"""Lazy Rasterio-backed tile dataset for Team 1 SAR segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio
import torch
from rasterio.transform import Affine
from rasterio.windows import Window, transform as window_transform
from torch.utils.data import Dataset


CATEGORIES = ("Oil", "Lookalike", "No oil")
DEFAULT_TILE_SIZE = 256


@dataclass(frozen=True)
class RasterPair:
    """Paths and identity for one full SAR image and its pixel-aligned mask."""

    category: str
    sample_id: str
    image_path: Path
    mask_path: Path


@dataclass(frozen=True)
class PairDiscoverySpec:
    """Map one logical category to physical image and mask directories."""

    category: str
    image_dir: str | Path
    mask_dir: str | Path
    mask_suffix: str = "_segmentation"


@dataclass(frozen=True)
class TileRecord:
    """Location and source georeferencing for one lazily loaded tile."""

    pair: RasterPair
    row_off: int
    col_off: int
    height: int
    width: int
    source_height: int
    source_width: int
    source_crs: str | None
    source_transform: tuple[float, float, float, float, float, float]
    tile_transform: tuple[float, float, float, float, float, float]


@dataclass(frozen=True)
class ExcludedRasterPair:
    """A source pair excluded because its image grid cannot tile exactly."""

    pair: RasterPair
    width: int
    height: int
    reason: str


@dataclass(frozen=True)
class TileablePairSelection:
    """Explicit result of separating tileable and non-tileable source pairs."""

    included: tuple[RasterPair, ...]
    excluded: tuple[ExcludedRasterPair, ...]


def _affine_values(transform: Affine) -> tuple[float, float, float, float, float, float]:
    return (
        transform.a,
        transform.b,
        transform.c,
        transform.d,
        transform.e,
        transform.f,
    )


def discover_pairs(
    dataset_root: str | Path,
    *,
    specs: Sequence[PairDiscoverySpec] | None = None,
    categories: Sequence[str] = CATEGORIES,
) -> list[RasterPair]:
    """Discover pairs using explicit specs or the convenient Part III layout."""

    root = Path(dataset_root)
    active_specs = (
        tuple(specs)
        if specs is not None
        else tuple(
            PairDiscoverySpec(
                category=category,
                image_dir=Path("Images") / category,
                mask_dir=Path("Mask") / category,
            )
            for category in categories
        )
    )
    pairs: list[RasterPair] = []
    identities: set[tuple[str, str]] = set()

    for spec in active_specs:
        image_dir = Path(spec.image_dir)
        mask_dir = Path(spec.mask_dir)
        if not image_dir.is_absolute():
            image_dir = root / image_dir
        if not mask_dir.is_absolute():
            mask_dir = root / mask_dir
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        if not mask_dir.is_dir():
            raise FileNotFoundError(f"Mask directory not found: {mask_dir}")

        image_paths = sorted(
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
        )
        expected_masks: set[Path] = set()

        for image_path in image_paths:
            sample_id = image_path.stem
            identity = (spec.category, sample_id)
            if identity in identities:
                raise ValueError(
                    "Duplicate pair identity discovered: "
                    f"category={spec.category!r}, sample_id={sample_id!r}"
                )
            identities.add(identity)

            mask_path = mask_dir / f"{sample_id}{spec.mask_suffix}{image_path.suffix}"
            expected_masks.add(mask_path)
            if not mask_path.is_file():
                raise FileNotFoundError(
                    f"Mask not found for image {image_path}: expected {mask_path}"
                )
            pairs.append(
                RasterPair(
                    category=spec.category,
                    sample_id=sample_id,
                    image_path=image_path,
                    mask_path=mask_path,
                )
            )

        actual_masks = {
            path
            for path in mask_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
        }
        orphan_masks = sorted(actual_masks - expected_masks)
        if orphan_masks:
            raise ValueError(
                f"Orphan mask(s) found for category {spec.category!r}: "
                + ", ".join(str(path) for path in orphan_masks)
            )

    return pairs


def filter_tileable_pairs(
    pairs: Sequence[RasterPair],
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> TileablePairSelection:
    """Separate non-divisible images without cropping, padding, or hiding them."""

    if tile_size <= 0:
        raise ValueError("tile_size must be positive")

    included: list[RasterPair] = []
    excluded: list[ExcludedRasterPair] = []
    for pair in pairs:
        with rasterio.open(pair.image_path) as source:
            width = source.width
            height = source.height
        if width % tile_size or height % tile_size:
            excluded.append(
                ExcludedRasterPair(
                    pair=pair,
                    width=width,
                    height=height,
                    reason=(
                        f"image dimensions {width}x{height} are not divisible "
                        f"by tile_size={tile_size}"
                    ),
                )
            )
        else:
            included.append(pair)
    return TileablePairSelection(tuple(included), tuple(excluded))


class SarTileDataset(Dataset[dict[str, object]]):
    """Expose aligned fixed-size SAR/mask windows without caching raster pixels."""

    def __init__(
        self,
        pairs: Sequence[RasterPair],
        *,
        tile_size: int = DEFAULT_TILE_SIZE,
    ) -> None:
        if tile_size <= 0:
            raise ValueError("tile_size must be positive")

        self.pairs = tuple(pairs)
        self.tile_size = tile_size
        self.tiles = tuple(self._build_tile_index())

    def _build_tile_index(self) -> list[TileRecord]:
        tiles: list[TileRecord] = []

        for pair in self.pairs:
            with rasterio.open(pair.image_path) as image_source:
                if image_source.count != 2:
                    raise ValueError(
                        f"Image must have exactly 2 bands: {pair.image_path} "
                        f"has {image_source.count}"
                    )
                source_height = image_source.height
                source_width = image_source.width
                source_crs = str(image_source.crs) if image_source.crs else None
                source_affine = image_source.transform

            with rasterio.open(pair.mask_path) as mask_source:
                if mask_source.count != 1:
                    raise ValueError(
                        f"Mask must have exactly 1 band: {pair.mask_path} "
                        f"has {mask_source.count}"
                    )
                if (mask_source.height, mask_source.width) != (
                    source_height,
                    source_width,
                ):
                    raise ValueError(
                        "Image and mask dimensions differ for "
                        f"{pair.category}/{pair.sample_id}: image is "
                        f"{source_width}x{source_height}, mask is "
                        f"{mask_source.width}x{mask_source.height}"
                    )

            if source_height % self.tile_size or source_width % self.tile_size:
                raise ValueError(
                    f"Source dimensions must be divisible by tile_size={self.tile_size}: "
                    f"{pair.image_path} is {source_width}x{source_height}"
                )

            for row_off in range(0, source_height, self.tile_size):
                for col_off in range(0, source_width, self.tile_size):
                    window = Window(
                        col_off=col_off,
                        row_off=row_off,
                        width=self.tile_size,
                        height=self.tile_size,
                    )
                    tiles.append(
                        TileRecord(
                            pair=pair,
                            row_off=row_off,
                            col_off=col_off,
                            height=self.tile_size,
                            width=self.tile_size,
                            source_height=source_height,
                            source_width=source_width,
                            source_crs=source_crs,
                            source_transform=_affine_values(source_affine),
                            tile_transform=_affine_values(
                                window_transform(window, source_affine)
                            ),
                        )
                    )

        return tiles

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, index: int) -> dict[str, object]:
        tile = self.tiles[index]
        window = Window(
            col_off=tile.col_off,
            row_off=tile.row_off,
            width=tile.width,
            height=tile.height,
        )

        with rasterio.open(tile.pair.image_path) as image_source:
            image = image_source.read(
                indexes=(1, 2),
                window=window,
                out_dtype="float32",
            )

        with rasterio.open(tile.pair.mask_path) as mask_source:
            mask = mask_source.read(1, window=window)

        unique_mask_values = np.unique(mask)
        if not np.isin(unique_mask_values, (0, 1)).all():
            raise ValueError(
                f"Mask tile contains values outside 0/1: {tile.pair.mask_path} "
                f"at row={tile.row_off}, col={tile.col_off}; "
                f"found {unique_mask_values.tolist()}"
            )

        image_tensor = torch.from_numpy(image)
        mask_tensor = torch.from_numpy(mask.astype(np.float32, copy=False)).unsqueeze(0)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "category": tile.pair.category,
            "sample_id": tile.pair.sample_id,
            "image_path": str(tile.pair.image_path),
            "mask_path": str(tile.pair.mask_path),
            "row_off": tile.row_off,
            "col_off": tile.col_off,
            "source_height": tile.source_height,
            "source_width": tile.source_width,
            "source_crs": tile.source_crs,
            "source_transform": tile.source_transform,
            "tile_transform": tile.tile_transform,
        }

"""Streaming descriptive statistics for two-band Team 1 SAR rasters."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import rasterio
from rasterio.windows import Window

from team1_detection.dataset import PairDiscoverySpec, RasterPair, discover_pairs


PERCENTILES = (0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9)


@dataclass
class _BandChunk:
    finite_count: int
    nan_count: int
    pos_inf_count: int
    neg_inf_count: int
    zero_count: int
    minimum: float | None
    maximum: float | None
    mean: float
    m2: float
    percentile_samples: np.ndarray


def _summarize_band(values: np.ndarray, sampled_values: np.ndarray) -> _BandChunk:
    finite_values = values[np.isfinite(values)]
    finite_count = int(finite_values.size)
    if finite_count:
        mean = float(np.mean(finite_values, dtype=np.float64))
        variance = float(np.var(finite_values, dtype=np.float64))
        minimum = float(np.min(finite_values))
        maximum = float(np.max(finite_values))
        zero_count = int(np.count_nonzero(finite_values == 0))
    else:
        mean = 0.0
        variance = 0.0
        minimum = None
        maximum = None
        zero_count = 0
    return _BandChunk(
        finite_count=finite_count,
        nan_count=int(np.isnan(values).sum()),
        pos_inf_count=int(np.isposinf(values).sum()),
        neg_inf_count=int(np.isneginf(values).sum()),
        zero_count=zero_count,
        minimum=minimum,
        maximum=maximum,
        mean=mean,
        m2=variance * finite_count,
        percentile_samples=sampled_values[np.isfinite(sampled_values)].astype(
            np.float32, copy=False
        ),
    )


@dataclass
class _BandAccumulator:
    finite_count: int = 0
    nan_count: int = 0
    pos_inf_count: int = 0
    neg_inf_count: int = 0
    zero_count: int = 0
    minimum: float = float("inf")
    maximum: float = float("-inf")
    mean: float = 0.0
    m2: float = 0.0
    percentile_samples: list[np.ndarray] = field(default_factory=list)

    def merge(self, chunk: _BandChunk) -> None:
        self.nan_count += chunk.nan_count
        self.pos_inf_count += chunk.pos_inf_count
        self.neg_inf_count += chunk.neg_inf_count
        self.zero_count += chunk.zero_count

        if chunk.finite_count:
            delta = chunk.mean - self.mean
            combined_count = self.finite_count + chunk.finite_count
            self.mean += delta * chunk.finite_count / combined_count
            self.m2 += (
                chunk.m2
                + delta
                * delta
                * self.finite_count
                * chunk.finite_count
                / combined_count
            )
            self.finite_count = combined_count
            self.minimum = min(self.minimum, chunk.minimum)
            self.maximum = max(self.maximum, chunk.maximum)

        if chunk.percentile_samples.size:
            self.percentile_samples.append(chunk.percentile_samples)

    def result(self) -> dict[str, object]:
        samples = (
            np.concatenate(self.percentile_samples)
            if self.percentile_samples
            else np.empty(0, dtype=np.float32)
        )
        percentiles = {
            f"{percentile:g}": float(np.percentile(samples, percentile))
            for percentile in PERCENTILES
        } if samples.size else {f"{percentile:g}": None for percentile in PERCENTILES}
        return {
            "finite_count": self.finite_count,
            "nan_count": self.nan_count,
            "pos_inf_count": self.pos_inf_count,
            "neg_inf_count": self.neg_inf_count,
            "zero_count": self.zero_count,
            "minimum": self.minimum if self.finite_count else None,
            "maximum": self.maximum if self.finite_count else None,
            "mean": self.mean if self.finite_count else None,
            "standard_deviation": (
                float(np.sqrt(self.m2 / self.finite_count))
                if self.finite_count
                else None
            ),
            "percentile_sample_count": int(samples.size),
            "percentiles": percentiles,
        }


def _image_path_and_category(item: RasterPair | str | Path) -> tuple[Path, str | None]:
    if isinstance(item, RasterPair):
        return item.image_path, item.category
    return Path(item), None


def _sample_positions(
    path: Path,
    category: str | None,
    *,
    width: int,
    height: int,
    samples_per_image: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    population = width * height
    sample_count = min(samples_per_image, population)
    identity = f"{seed}\0{category or ''}\0{path.resolve()}".encode("utf-8")
    derived_seed = int.from_bytes(hashlib.blake2b(identity, digest_size=8).digest())
    generator = np.random.default_rng(derived_seed)
    flat_indices = np.sort(
        generator.choice(population, size=sample_count, replace=False)
    )
    return flat_indices // width, flat_indices % width


def compute_data_statistics(
    items: Sequence[RasterPair | str | Path],
    *,
    by_category: bool = False,
    samples_per_image: int = 2048,
    seed: int = 0,
    rows_per_window: int = 256,
    progress_callback: Callable[[int, int, Path], None] | None = None,
) -> dict[str, object]:
    """Compute exact streaming moments and sampled percentiles for two bands."""

    if samples_per_image <= 0:
        raise ValueError("samples_per_image must be positive")
    if rows_per_window <= 0:
        raise ValueError("rows_per_window must be positive")

    global_accumulators = (_BandAccumulator(), _BandAccumulator())
    category_accumulators: dict[str, tuple[_BandAccumulator, _BandAccumulator]] = {}
    total = len(items)

    for position, item in enumerate(items, start=1):
        image_path, category = _image_path_and_category(item)
        with rasterio.open(image_path) as source:
            if source.count != 2:
                raise ValueError(
                    f"Image must have exactly 2 bands: {image_path} has {source.count}"
                )
            sample_rows, sample_cols = _sample_positions(
                image_path,
                category,
                width=source.width,
                height=source.height,
                samples_per_image=samples_per_image,
                seed=seed,
            )
            active_category = None
            if by_category and category is not None:
                active_category = category_accumulators.setdefault(
                    category, (_BandAccumulator(), _BandAccumulator())
                )

            for row_off in range(0, source.height, rows_per_window):
                height = min(rows_per_window, source.height - row_off)
                window = Window(0, row_off, source.width, height)
                values = source.read((1, 2), window=window)
                selected = (sample_rows >= row_off) & (
                    sample_rows < row_off + height
                )
                local_rows = sample_rows[selected] - row_off
                local_cols = sample_cols[selected]

                for band_index in range(2):
                    band_values = values[band_index]
                    sampled_values = band_values[local_rows, local_cols]
                    chunk = _summarize_band(
                        band_values, sampled_values
                    )
                    global_accumulators[band_index].merge(chunk)
                    if active_category is not None:
                        active_category[band_index].merge(chunk)

        if progress_callback is not None:
            progress_callback(position, total, image_path)

    return {
        "image_count": total,
        "samples_per_image": samples_per_image,
        "seed": seed,
        "global": {
            "band_1": global_accumulators[0].result(),
            "band_2": global_accumulators[1].result(),
        },
        "categories": {
            category: {
                "band_1": accumulators[0].result(),
                "band_2": accumulators[1].result(),
            }
            for category, accumulators in category_accumulators.items()
        },
    }


def parts_i_ii_specs() -> tuple[PairDiscoverySpec, ...]:
    """Return explicit relative discovery rules for the extracted Parts I/II data."""

    return (
        PairDiscoverySpec(
            "Oil",
            Path("01_Train_Val_Oil_Spill_images-1") / "Oil",
            Path("01_Train_Val_Oil_Spill_mask-1") / "Mask_oil",
            "",
        ),
        PairDiscoverySpec(
            "Lookalike",
            Path("01_Train_Val_Lookalike_images-2") / "Lookalike",
            Path("01_Train_Val_Lookalike_mask-2") / "Mask_lookalike",
            "",
        ),
        PairDiscoverySpec(
            "No oil",
            Path("01_Train_Val_No_Oil_Images-2") / "No_oil",
            Path("01_Train_Val_No_Oil_mask") / "Mask_no_oil",
            "",
        ),
    )


def format_report(report: dict[str, object]) -> str:
    """Format the statistics dictionary as a concise readable report."""

    lines = [
        f"Images: {report['image_count']}",
        f"Percentile samples per image: {report['samples_per_image']}",
        f"Seed: {report['seed']}",
    ]
    sections = [("Global", report["global"])]
    sections.extend(
        (f"Category: {category}", values)
        for category, values in report["categories"].items()
    )
    for title, bands in sections:
        lines.append(f"\n{title}")
        for band_name, values in bands.items():
            lines.append(
                f"  {band_name.replace('_', ' ').title()}: "
                f"count={values['finite_count']} nan={values['nan_count']} "
                f"+inf={values['pos_inf_count']} -inf={values['neg_inf_count']} "
                f"zero={values['zero_count']} min={values['minimum']} "
                f"max={values['maximum']} mean={values['mean']} "
                f"std={values['standard_deviation']}"
            )
            percentile_text = " ".join(
                f"p{key}={value}" for key, value in values["percentiles"].items()
            )
            lines.append(
                f"    percentiles (n={values['percentile_sample_count']}): "
                + percentile_text
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--samples-per-image", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rows-per-window", type=int, default=256)
    parser.add_argument("--by-category", action="store_true")
    parser.add_argument("--json", action="store_true", dest="json_output")
    parser.add_argument("--progress-every", type=int, default=100)
    args = parser.parse_args()

    pairs = discover_pairs(args.dataset_root, specs=parts_i_ii_specs())
    started = time.perf_counter()

    def progress(position: int, total: int, path: Path) -> None:
        if args.progress_every > 0 and (
            position % args.progress_every == 0 or position == total
        ):
            print(f"Processed {position}/{total}: {path.name}", file=sys.stderr)

    report = compute_data_statistics(
        pairs,
        by_category=args.by_category,
        samples_per_image=args.samples_per_image,
        seed=args.seed,
        rows_per_window=args.rows_per_window,
        progress_callback=progress,
    )
    report["runtime_seconds"] = time.perf_counter() - started
    if args.json_output:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print(format_report(report))
        print(f"\nRuntime seconds: {report['runtime_seconds']:.3f}")


if __name__ == "__main__":
    main()

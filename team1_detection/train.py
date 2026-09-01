"""Initial source-split training pipeline for two-band SAR segmentation."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import rasterio
import torch
import torch.nn.functional as F
from rasterio.windows import Window
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler

from team1_detection.data_stats import parts_i_ii_specs
from team1_detection.dataset import (
    DEFAULT_TILE_SIZE,
    RasterPair,
    SarTileDataset,
    TileRecord,
    discover_pairs,
    filter_tileable_pairs,
)
from team1_detection.preprocess import (
    INITIAL_PREPROCESSING,
    PREPROCESSING_VERSION,
    preprocess_sar,
)


SAMPLING_GROUPS = ("positive_oil", "lookalike_negative", "other_negative")


@dataclass(frozen=True)
class TrainingModelConfig:
    encoder_name: str = "resnet34"
    encoder_weights: str | None = "imagenet"
    in_channels: int = 2
    classes: int = 1
    activation: None = None


@dataclass(frozen=True)
class SourceSplit:
    train: tuple[RasterPair, ...]
    validation: tuple[RasterPair, ...]


@dataclass(frozen=True)
class TileLabel:
    index: int
    category: str
    sample_id: str
    row_off: int
    col_off: int
    positive: bool
    sampling_group: str


def split_source_pairs(
    pairs: Sequence[RasterPair],
    *,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> SourceSplit:
    """Deterministically stratify complete source images by logical category."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")

    by_category: dict[str, list[RasterPair]] = {}
    for pair in pairs:
        by_category.setdefault(pair.category, []).append(pair)

    train: list[RasterPair] = []
    validation: list[RasterPair] = []
    generator = random.Random(seed)
    for category in sorted(by_category):
        category_pairs = sorted(
            by_category[category], key=lambda pair: (pair.sample_id, str(pair.image_path))
        )
        generator.shuffle(category_pairs)
        if len(category_pairs) < 2:
            raise ValueError(
                f"Category {category!r} needs at least two source images to split"
            )
        validation_count = min(
            len(category_pairs) - 1,
            max(1, round(len(category_pairs) * validation_fraction)),
        )
        validation.extend(category_pairs[:validation_count])
        train.extend(category_pairs[validation_count:])

    order = lambda pair: (pair.category, pair.sample_id, str(pair.image_path))
    return SourceSplit(tuple(sorted(train, key=order)), tuple(sorted(validation, key=order)))


class PreprocessedTileDataset(Dataset[dict[str, object]]):
    """Apply the shared preprocessing contract to raw lazy raster tiles."""

    def __init__(self, raw_dataset: SarTileDataset) -> None:
        self.raw_dataset = raw_dataset

    def __len__(self) -> int:
        return len(self.raw_dataset)

    def __getitem__(self, index: int) -> dict[str, object]:
        raw = self.raw_dataset[index]
        image, valid_mask = preprocess_sar(raw["image"])
        return {
            "image": image,
            "target": raw["mask"],
            "valid_mask": valid_mask,
            "category": raw["category"],
            "sample_id": raw["sample_id"],
            "row_off": raw["row_off"],
            "col_off": raw["col_off"],
        }


def _sampling_group(tile: TileRecord, positive: bool) -> str:
    if positive:
        if tile.pair.category != "Oil":
            raise ValueError(
                f"Positive mask found outside Oil category: {tile.pair.category}/"
                f"{tile.pair.sample_id}"
            )
        return "positive_oil"
    if tile.pair.category == "Lookalike":
        return "lookalike_negative"
    return "other_negative"


def build_tile_labels(dataset: SarTileDataset) -> tuple[TileLabel, ...]:
    """Read each mask tile once and classify it for balanced sampling."""

    labels: list[TileLabel] = []
    current_path: Path | None = None
    source: rasterio.DatasetReader | None = None
    try:
        for index, tile in enumerate(dataset.tiles):
            if tile.pair.mask_path != current_path:
                if source is not None:
                    source.close()
                source = rasterio.open(tile.pair.mask_path)
                current_path = tile.pair.mask_path
            mask = source.read(
                1,
                window=Window(tile.col_off, tile.row_off, tile.width, tile.height),
            )
            unique = set(mask.reshape(-1).tolist())
            if not unique.issubset({0, 1}):
                raise ValueError(
                    f"Mask tile contains values outside 0/1: {tile.pair.mask_path} "
                    f"at row={tile.row_off}, col={tile.col_off}; found {sorted(unique)}"
                )
            positive = bool(mask.any())
            labels.append(
                TileLabel(
                    index=index,
                    category=tile.pair.category,
                    sample_id=tile.pair.sample_id,
                    row_off=tile.row_off,
                    col_off=tile.col_off,
                    positive=positive,
                    sampling_group=_sampling_group(tile, positive),
                )
            )
    finally:
        if source is not None:
            source.close()
    return tuple(labels)


def make_balanced_sampler(
    labels: Sequence[TileLabel],
    *,
    seed: int,
    num_samples: int | None = None,
) -> tuple[Sampler[int], dict[str, int]]:
    """Weight three tile groups equally and sample reproducibly with replacement."""

    counts = Counter(label.sampling_group for label in labels)
    missing = [group for group in SAMPLING_GROUPS if counts[group] == 0]
    if missing:
        raise ValueError(f"Cannot balance training tiles; empty groups: {missing}")
    weights = torch.tensor(
        [1.0 / counts[label.sampling_group] for label in labels], dtype=torch.double
    )
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights,
        num_samples=num_samples if num_samples is not None else len(labels),
        replacement=True,
        generator=generator,
    )
    return sampler, {group: counts[group] for group in SAMPLING_GROUPS}


class MaskedFocalLoss(nn.Module):
    """Binary focal loss on logits, averaged only over valid SAR pixels."""

    def __init__(self, *, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if gamma < 0.0:
            raise ValueError("gamma must be non-negative")
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        if logits.shape != target.shape or logits.shape != valid_mask.shape:
            raise ValueError("logits, target, and valid_mask must have identical shapes")
        target = target.to(dtype=logits.dtype)
        valid = valid_mask.to(dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        probability = torch.sigmoid(logits)
        p_t = probability * target + (1.0 - probability) * (1.0 - target)
        alpha_t = self.alpha * target + (1.0 - self.alpha) * (1.0 - target)
        loss = alpha_t * (1.0 - p_t).pow(self.gamma) * bce * valid
        valid_count = valid.sum()
        if valid_count.item() == 0:
            return logits.sum() * 0.0
        return loss.sum() / valid_count


@dataclass
class BinaryMetricAccumulator:
    threshold: float = 0.5
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")

    def update(
        self, logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor
    ) -> None:
        if logits.shape != target.shape or logits.shape != valid_mask.shape:
            raise ValueError("logits, target, and valid_mask must have identical shapes")
        prediction = torch.sigmoid(logits) >= self.threshold
        truth = target >= 0.5
        valid = valid_mask >= 0.5
        self.true_positive += int((prediction & truth & valid).sum().item())
        self.false_positive += int((prediction & ~truth & valid).sum().item())
        self.false_negative += int((~prediction & truth & valid).sum().item())

    def compute(self) -> dict[str, float]:
        tp, fp, fn = self.true_positive, self.false_positive, self.false_negative
        return {
            "dice": (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 1.0,
            "iou": (tp / (tp + fp + fn)) if (tp + fp + fn) else 1.0,
            "precision": (tp / (tp + fp)) if (tp + fp) else (1.0 if fn == 0 else 0.0),
            "recall": (tp / (tp + fn)) if (tp + fn) else 1.0,
        }


def build_model(config: TrainingModelConfig = TrainingModelConfig()) -> nn.Module:
    """Build the locked initial U-Net++ training architecture."""

    import segmentation_models_pytorch as smp

    return smp.UnetPlusPlus(**asdict(config))


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    validation_metrics: dict[str, float],
    model_config: TrainingModelConfig,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": asdict(model_config),
            "preprocessing": {
                "version": PREPROCESSING_VERSION,
                **asdict(INITIAL_PREPROCESSING),
            },
            "epoch": epoch,
            "validation_metrics": validation_metrics,
        },
        destination,
    )
    return destination


def _category_counts(pairs: Sequence[RasterPair]) -> dict[str, int]:
    return dict(sorted(Counter(pair.category for pair in pairs).items()))


def _tile_count(pairs: Sequence[RasterPair], tile_size: int) -> int:
    count = 0
    for pair in pairs:
        with rasterio.open(pair.image_path) as source:
            count += (source.height // tile_size) * (source.width // tile_size)
    return count


def _smoke_subset(pairs: Sequence[RasterPair], per_category: int) -> tuple[RasterPair, ...]:
    counts: Counter[str] = Counter()
    selected: list[RasterPair] = []
    for pair in pairs:
        if counts[pair.category] < per_category:
            selected.append(pair)
            counts[pair.category] += 1
    return tuple(selected)


def _run_training_epoch(
    model: nn.Module,
    loader: DataLoader[dict[str, object]],
    optimizer: torch.optim.Optimizer,
    loss_function: MaskedFocalLoss,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict[str, float | int]:
    model.train()
    losses: list[float] = []
    batches_processed = 0
    samples_processed = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for batch_index, batch in enumerate(loader):
        image = batch["image"].to(device)
        target = batch["target"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(image)
        loss = loss_function(logits, target, valid_mask)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        batches_processed += 1
        samples_processed += image.shape[0]
        if max_batches is not None and batch_index + 1 >= max_batches:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return {
        "loss": sum(losses) / len(losses),
        "batches_processed": batches_processed,
        "samples_processed": samples_processed,
        "elapsed_seconds": elapsed,
        "seconds_per_batch": elapsed / batches_processed,
        "samples_per_second": samples_processed / elapsed,
    }


def _validate(
    model: nn.Module,
    loader: DataLoader[dict[str, object]],
    loss_function: MaskedFocalLoss,
    device: torch.device,
    *,
    threshold: float,
    max_batches: int | None = None,
) -> dict[str, float | int]:
    model.eval()
    metrics = BinaryMetricAccumulator(threshold=threshold)
    losses: list[float] = []
    batches_processed = 0
    samples_processed = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            image = batch["image"].to(device)
            target = batch["target"].to(device)
            valid_mask = batch["valid_mask"].to(device)
            logits = model(image)
            losses.append(float(loss_function(logits, target, valid_mask).cpu()))
            metrics.update(logits, target, valid_mask)
            batches_processed += 1
            samples_processed += image.shape[0]
            if max_batches is not None and batch_index + 1 >= max_batches:
                break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    return {
        "loss": sum(losses) / len(losses),
        **metrics.compute(),
        "batches_processed": batches_processed,
        "samples_processed": samples_processed,
        "elapsed_seconds": elapsed,
        "seconds_per_batch": elapsed / batches_processed,
        "samples_per_second": samples_processed / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("models/training"))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-validation-batches", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive")
    if args.max_train_batches is not None and args.max_train_batches <= 0:
        parser.error("max-train-batches must be positive")
    if args.max_validation_batches is not None and args.max_validation_batches <= 0:
        parser.error("max-validation-batches must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    started = time.perf_counter()
    pairs = discover_pairs(args.dataset_root, specs=parts_i_ii_specs())
    selection = filter_tileable_pairs(pairs, tile_size=args.tile_size)
    for excluded in selection.excluded:
        print(
            f"EXCLUDED {excluded.pair.category}/{excluded.pair.sample_id}: "
            f"{excluded.reason}"
        )
    split = split_source_pairs(
        selection.included,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    full_train_count = _tile_count(split.train, args.tile_size)
    full_validation_count = _tile_count(split.validation, args.tile_size)
    train_pairs = _smoke_subset(split.train, 2) if args.smoke_test else split.train
    validation_pairs = (
        _smoke_subset(split.validation, 1) if args.smoke_test else split.validation
    )

    raw_train = SarTileDataset(train_pairs, tile_size=args.tile_size)
    raw_validation = SarTileDataset(validation_pairs, tile_size=args.tile_size)
    labels = build_tile_labels(raw_train)
    smoke_samples = min(len(labels), args.batch_size * 2) if args.smoke_test else None
    sampler, sampler_counts = make_balanced_sampler(
        labels, seed=args.seed, num_samples=smoke_samples
    )
    train_loader = DataLoader(
        PreprocessedTileDataset(raw_train),
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
    )
    validation_loader = DataLoader(
        PreprocessedTileDataset(raw_validation),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device(args.device)
    model_config = TrainingModelConfig()
    model = build_model(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_function = MaskedFocalLoss(alpha=args.alpha, gamma=args.gamma)
    best_dice = float("-inf")
    best_checkpoint: Path | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        train_result = _run_training_epoch(
            model,
            train_loader,
            optimizer,
            loss_function,
            device,
            max_batches=2 if args.smoke_test else args.max_train_batches,
        )
        validation_metrics = _validate(
            model,
            validation_loader,
            loss_function,
            device,
            threshold=args.threshold,
            max_batches=2 if args.smoke_test else args.max_validation_batches,
        )
        epoch_result = {
            "epoch": epoch,
            "train": train_result,
            "validation": validation_metrics,
        }
        history.append(epoch_result)
        print(json.dumps(epoch_result, sort_keys=True))
        if validation_metrics["dice"] > best_dice:
            best_dice = validation_metrics["dice"]
            best_checkpoint = save_checkpoint(
                args.output_dir / "best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                validation_metrics=validation_metrics,
                model_config=model_config,
            )

    gpu_peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )
    full_train_batches = math.ceil(full_train_count / args.batch_size)
    full_validation_batches = math.ceil(full_validation_count / args.batch_size)
    latest_train = history[-1]["train"]
    latest_validation = history[-1]["validation"]
    estimated_train_seconds = (
        latest_train["seconds_per_batch"] * full_train_batches
    )
    estimated_validation_seconds = (
        latest_validation["seconds_per_batch"] * full_validation_batches
    )
    summary = {
        "model_config": asdict(model_config),
        "optimizer": "AdamW",
        "device": str(device),
        "source_counts": {
            "train": _category_counts(split.train),
            "validation": _category_counts(split.validation),
        },
        "full_tile_counts": {
            "train": full_train_count,
            "validation": full_validation_count,
        },
        "full_batch_counts": {
            "train": full_train_batches,
            "validation": full_validation_batches,
        },
        "estimated_full_epoch_seconds": {
            "train": estimated_train_seconds,
            "validation": estimated_validation_seconds,
            "total": estimated_train_seconds + estimated_validation_seconds,
        },
        "active_tile_counts": {
            "train": len(raw_train),
            "validation": len(raw_validation),
        },
        "sampler_group_counts": sampler_counts,
        "excluded": [
            {
                "category": item.pair.category,
                "sample_id": item.pair.sample_id,
                "width": item.width,
                "height": item.height,
                "reason": item.reason,
            }
            for item in selection.excluded
        ],
        "initial_reporting_threshold": args.threshold,
        "history": history,
        "checkpoint": str(best_checkpoint) if best_checkpoint else None,
        "gpu_peak_memory_mb": gpu_peak_mb,
        "runtime_seconds": time.perf_counter() - started,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

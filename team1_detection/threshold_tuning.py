"""Tune a probability threshold on the fixed Parts I/II validation split."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from team1_detection.data_stats import parts_i_ii_specs
from team1_detection.dataset import DEFAULT_TILE_SIZE, SarTileDataset, discover_pairs, filter_tileable_pairs
from team1_detection.preprocess import INITIAL_PREPROCESSING, PREPROCESSING_VERSION
from team1_detection.train import (
    PreprocessedTileDataset,
    TrainingModelConfig,
    build_model,
    split_source_pairs,
)


DEFAULT_THRESHOLDS = tuple(value / 100 for value in range(10, 91, 5))


class ThresholdSweepAccumulator:
    """Accumulate valid-pixel confusion counts for many thresholds at once."""

    def __init__(self, thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS) -> None:
        if not thresholds or any(not 0.0 <= value <= 1.0 for value in thresholds):
            raise ValueError("thresholds must be non-empty and between 0 and 1")
        if len(set(thresholds)) != len(thresholds):
            raise ValueError("thresholds must be unique")
        self.thresholds = thresholds
        self._true_positive: torch.Tensor | None = None
        self._false_positive: torch.Tensor | None = None
        self._false_negative: torch.Tensor | None = None

    def update(
        self,
        probabilities: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if probabilities.shape != target.shape or probabilities.shape != valid_mask.shape:
            raise ValueError("probabilities, target, and valid_mask must have identical shapes")
        threshold_tensor = torch.tensor(
            self.thresholds, device=probabilities.device, dtype=probabilities.dtype
        ).view(-1, 1, 1, 1, 1)
        prediction = probabilities.unsqueeze(0) >= threshold_tensor
        truth = (target >= 0.5).unsqueeze(0)
        valid = (valid_mask >= 0.5).unsqueeze(0)
        dimensions = tuple(range(1, prediction.ndim))
        true_positive = (prediction & truth & valid).sum(dim=dimensions)
        false_positive = (prediction & ~truth & valid).sum(dim=dimensions)
        false_negative = (~prediction & truth & valid).sum(dim=dimensions)
        if self._true_positive is None:
            self._true_positive = torch.zeros_like(true_positive)
            self._false_positive = torch.zeros_like(false_positive)
            self._false_negative = torch.zeros_like(false_negative)
        self._true_positive += true_positive
        self._false_positive += false_positive
        self._false_negative += false_negative

    def compute(self) -> list[dict[str, float]]:
        if self._true_positive is None:
            raise ValueError("No validation batches were accumulated")
        counts = zip(
            self._true_positive.cpu().tolist(),
            self._false_positive.cpu().tolist(),
            self._false_negative.cpu().tolist(),
        )
        results = []
        for threshold, (tp, fp, fn) in zip(self.thresholds, counts):
            results.append(
                {
                    "threshold": threshold,
                    "dice": 2.0 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
                    "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
                    "precision": tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0),
                    "recall": tp / (tp + fn) if (tp + fn) else 1.0,
                }
            )
        return results


def _load_checkpoint(path: Path) -> tuple[dict[str, Any], TrainingModelConfig]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    required = {"epoch", "model_config", "model_state_dict", "preprocessing", "validation_metrics"}
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(f"Checkpoint is missing required metadata: {sorted(missing)}")
    expected_preprocessing = {
        "version": PREPROCESSING_VERSION,
        **asdict(INITIAL_PREPROCESSING),
    }
    if checkpoint["preprocessing"] != expected_preprocessing:
        raise ValueError("Checkpoint preprocessing metadata differs from the current contract")
    return checkpoint, TrainingModelConfig(**checkpoint["model_config"])


def evaluate_thresholds(
    *,
    dataset_root: Path,
    checkpoint_path: Path,
    batch_size: int = 4,
    device: str = "cuda",
    seed: int = 42,
    validation_fraction: float = 0.2,
    tile_size: int = DEFAULT_TILE_SIZE,
    num_workers: int = 0,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Run the model once per validation batch and score every threshold."""

    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")
    started = time.perf_counter()
    checkpoint, recorded_model_config = _load_checkpoint(checkpoint_path)
    pairs = discover_pairs(dataset_root, specs=parts_i_ii_specs())
    selection = filter_tileable_pairs(pairs, tile_size=tile_size)
    split = split_source_pairs(
        selection.included,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    raw_validation = SarTileDataset(split.validation, tile_size=tile_size)
    loader = DataLoader(
        PreprocessedTileDataset(raw_validation),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    construction_config = replace(recorded_model_config, encoder_weights=None)
    model = build_model(construction_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(target_device).eval()
    accumulator = ThresholdSweepAccumulator(thresholds)

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
        torch.cuda.synchronize(target_device)
    evaluation_started = time.perf_counter()
    batches_processed = 0
    samples_processed = 0
    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].to(target_device)
            target = batch["target"].to(target_device)
            valid_mask = batch["valid_mask"].to(target_device)
            probabilities = torch.sigmoid(model(image))
            accumulator.update(probabilities, target, valid_mask)
            batches_processed += 1
            samples_processed += image.shape[0]
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    evaluation_seconds = time.perf_counter() - evaluation_started
    results = accumulator.compute()
    best = max(results, key=lambda result: (result["dice"], result["iou"]))
    return {
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_validation_metrics": checkpoint["validation_metrics"],
        "model_config": asdict(recorded_model_config),
        "preprocessing": checkpoint["preprocessing"],
        "split": {
            "seed": seed,
            "validation_fraction": validation_fraction,
            "validation_sources": len(split.validation),
            "validation_tiles": len(raw_validation),
            "excluded_sources": [
                {"category": item.pair.category, "sample_id": item.pair.sample_id}
                for item in selection.excluded
            ],
        },
        "device": str(target_device),
        "batch_size": batch_size,
        "batches_processed": batches_processed,
        "samples_processed": samples_processed,
        "expected_batches": math.ceil(len(raw_validation) / batch_size),
        "evaluation_seconds": evaluation_seconds,
        "total_runtime_seconds": time.perf_counter() - started,
        "gpu_peak_memory_mb": (
            torch.cuda.max_memory_allocated(target_device) / (1024**2)
            if target_device.type == "cuda"
            else None
        ),
        "thresholds": results,
        "best": best,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    report = evaluate_thresholds(
        dataset_root=args.dataset_root,
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        tile_size=args.tile_size,
        num_workers=args.num_workers,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

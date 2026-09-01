from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch

from team1_detection.dataset import RasterPair, SarTileDataset
from team1_detection.preprocess import preprocess_sar
from team1_detection.train import (
    BinaryMetricAccumulator,
    MaskedFocalLoss,
    PreprocessedTileDataset,
    TileLabel,
    TrainingModelConfig,
    make_balanced_sampler,
    save_checkpoint,
    split_source_pairs,
)


def _pairs(tmp_path: Path) -> list[RasterPair]:
    pairs = []
    for category in ("Oil", "Lookalike", "No oil"):
        for sample_id in range(10):
            pairs.append(
                RasterPair(
                    category,
                    f"{sample_id:05d}",
                    tmp_path / category / f"{sample_id:05d}.tif",
                    tmp_path / category / f"{sample_id:05d}_mask.tif",
                )
            )
    return pairs


def test_source_split_is_deterministic_stratified_and_has_no_leakage(
    tmp_path: Path,
) -> None:
    pairs = _pairs(tmp_path)

    first = split_source_pairs(pairs, seed=17)
    second = split_source_pairs(list(reversed(pairs)), seed=17)

    assert first == second
    train_ids = {(pair.category, pair.sample_id) for pair in first.train}
    validation_ids = {(pair.category, pair.sample_id) for pair in first.validation}
    assert train_ids.isdisjoint(validation_ids)
    assert {category: sum(p.category == category for p in first.train) for category in ("Oil", "Lookalike", "No oil")} == {"Oil": 8, "Lookalike": 8, "No oil": 8}
    assert {category: sum(p.category == category for p in first.validation) for category in ("Oil", "Lookalike", "No oil")} == {"Oil": 2, "Lookalike": 2, "No oil": 2}


def test_preprocessed_dataset_uses_shared_preprocessing(tmp_path: Path) -> None:
    image_path = tmp_path / "image.tif"
    mask_path = tmp_path / "mask.tif"
    image = np.stack(
        [np.full((2, 2), -32.133787, np.float32), np.full((2, 2), -20.273377, np.float32)]
    )
    image[:, 0, 0] = 0
    with rasterio.open(image_path, "w", driver="GTiff", width=2, height=2, count=2, dtype="float32") as dst:
        dst.write(image)
    with rasterio.open(mask_path, "w", driver="GTiff", width=2, height=2, count=1, dtype="uint8") as dst:
        dst.write(np.array([[0, 1], [0, 0]], dtype=np.uint8), 1)
    raw = SarTileDataset([RasterPair("Oil", "00000", image_path, mask_path)], tile_size=2)

    sample = PreprocessedTileDataset(raw)[0]
    expected_image, expected_valid = preprocess_sar(torch.from_numpy(image))

    assert torch.equal(sample["image"], expected_image)
    assert torch.equal(sample["valid_mask"], expected_valid)
    assert sample["target"].shape == (1, 2, 2)


def test_masked_focal_loss_ignores_invalid_pixels() -> None:
    loss = MaskedFocalLoss(alpha=0.25, gamma=2.0)
    target = torch.tensor([[[[1.0, 0.0]]]])
    valid = torch.tensor([[[[1.0, 0.0]]]])
    first = loss(torch.tensor([[[[0.0, -100.0]]]]), target, valid)
    second = loss(torch.tensor([[[[0.0, 100.0]]]]), target, valid)

    assert first.item() == pytest.approx(second.item())
    empty = loss(torch.ones(1, 1, 1, 1, requires_grad=True), torch.zeros(1, 1, 1, 1), torch.zeros(1, 1, 1, 1))
    empty.backward()
    assert empty.item() == 0.0


def test_metrics_ignore_invalid_pixels() -> None:
    metrics = BinaryMetricAccumulator(threshold=0.5)
    logits = torch.tensor([[[[10.0, 10.0, -10.0, 10.0]]]])
    target = torch.tensor([[[[1.0, 0.0, 1.0, 0.0]]]])
    valid = torch.tensor([[[[1.0, 1.0, 1.0, 0.0]]]])

    metrics.update(logits, target, valid)

    assert metrics.compute() == pytest.approx(
        {"dice": 0.5, "iou": 1 / 3, "precision": 0.5, "recall": 0.5}
    )


def _labels() -> list[TileLabel]:
    return [
        TileLabel(index, "Oil", str(index), 0, 0, True, "positive_oil")
        for index in range(2)
    ] + [
        TileLabel(index, "Lookalike", str(index), 0, 0, False, "lookalike_negative")
        for index in range(2, 12)
    ] + [
        TileLabel(index, "No oil", str(index), 0, 0, False, "other_negative")
        for index in range(12, 32)
    ]


def test_balanced_sampler_is_reproducible_and_approximately_equal() -> None:
    labels = _labels()
    first, counts = make_balanced_sampler(labels, seed=9, num_samples=3000)
    second, _ = make_balanced_sampler(labels, seed=9, num_samples=3000)

    first_indices = list(first)
    assert first_indices == list(second)
    sampled = {group: 0 for group in ("positive_oil", "lookalike_negative", "other_negative")}
    for index in first_indices:
        sampled[labels[index].sampling_group] += 1
    assert counts == {"positive_oil": 2, "lookalike_negative": 10, "other_negative": 20}
    assert all(900 <= count <= 1100 for count in sampled.values())


def test_checkpoint_contains_loader_compatible_state_and_metadata(tmp_path: Path) -> None:
    model = torch.nn.Conv2d(2, 1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    path = save_checkpoint(
        tmp_path / "best.pt",
        model=model,
        optimizer=optimizer,
        epoch=3,
        validation_metrics={"dice": 0.75},
        model_config=TrainingModelConfig(),
    )

    checkpoint = torch.load(path, weights_only=True)

    assert checkpoint["epoch"] == 3
    assert checkpoint["validation_metrics"]["dice"] == 0.75
    assert checkpoint["model_config"]["in_channels"] == 2
    assert checkpoint["preprocessing"]["version"] == "initial-zero-fill-v1"
    assert set(checkpoint["model_state_dict"]) == set(model.state_dict())

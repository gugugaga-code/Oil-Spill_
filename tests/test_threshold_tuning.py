import pytest
import torch

from team1_detection.train import BinaryMetricAccumulator
from team1_detection.threshold_tuning import ThresholdSweepAccumulator


def test_threshold_sweep_reuses_probabilities_and_matches_single_metrics() -> None:
    probabilities = torch.tensor([[[[0.9, 0.6, 0.4, 0.1]]]])
    logits = torch.logit(probabilities)
    target = torch.tensor([[[[1.0, 0.0, 1.0, 0.0]]]])
    valid = torch.tensor([[[[1.0, 1.0, 1.0, 0.0]]]])
    sweep = ThresholdSweepAccumulator((0.3, 0.5, 0.7))

    sweep.update(probabilities, target, valid)
    results = sweep.compute()

    for result in results:
        single = BinaryMetricAccumulator(threshold=result["threshold"])
        single.update(logits, target, valid)
        assert result == pytest.approx(
            {"threshold": result["threshold"], **single.compute()}
        )


def test_threshold_sweep_accumulates_multiple_batches() -> None:
    sweep = ThresholdSweepAccumulator((0.5,))
    sweep.update(torch.tensor([[[[0.9]]]]), torch.ones(1, 1, 1, 1), torch.ones(1, 1, 1, 1))
    sweep.update(torch.tensor([[[[0.9]]]]), torch.zeros(1, 1, 1, 1), torch.ones(1, 1, 1, 1))

    assert sweep.compute()[0] == pytest.approx(
        {"threshold": 0.5, "dice": 2 / 3, "iou": 0.5, "precision": 0.5, "recall": 1.0}
    )

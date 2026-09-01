"""Final two-band U-Net++ inference using the shared SAR preprocessing contract."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from team1_detection.preprocess import (
    INITIAL_PREPROCESSING,
    PREPROCESSING_VERSION,
    preprocess_sar,
)


MODEL_PATH_ENV = "OIL_SPILL_MODEL_PATH"
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "full-training" / "best.pt"
)
DEFAULT_THRESHOLD = 0.55


@dataclass(frozen=True)
class ModelConfig:
    """Architecture metadata recorded by the trained epoch-1 checkpoint."""

    encoder_name: str = "resnet34"
    encoder_weights: str | None = "imagenet"
    in_channels: int = 2
    classes: int = 1
    activation: None = None


def _build_unetplusplus(config: ModelConfig) -> nn.Module:
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise RuntimeError(
            "segmentation-models-pytorch is required to construct U-Net++. "
            "Install the dependencies from requirements.txt."
        ) from exc
    return smp.UnetPlusPlus(**asdict(config))


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a PyTorch state dictionary.")
    for key in ("state_dict", "model_state_dict"):
        candidate = checkpoint.get(key)
        if isinstance(candidate, dict):
            checkpoint = candidate
            break
    if not checkpoint or not all(isinstance(key, str) for key in checkpoint):
        raise ValueError(
            "Checkpoint does not contain a state_dict or model_state_dict."
        )
    return {key.removeprefix("module."): value for key, value in checkpoint.items()}


def _validate_checkpoint_metadata(checkpoint: Any, config: ModelConfig) -> None:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a dictionary with model metadata.")
    if checkpoint.get("model_config") != asdict(config):
        raise ValueError("Checkpoint model configuration differs from inference config")
    expected_preprocessing = {
        "version": PREPROCESSING_VERSION,
        **asdict(INITIAL_PREPROCESSING),
    }
    if checkpoint.get("preprocessing") != expected_preprocessing:
        raise ValueError(
            "Checkpoint preprocessing metadata differs from the shared contract"
        )


@lru_cache(maxsize=4)
def load_model(
    model_path: str | Path | None = None,
    *,
    device: str = "cpu",
    config: ModelConfig = ModelConfig(),
) -> nn.Module:
    """Strictly load the trained model once and return it in evaluation mode.

    ImageNet initialization is not downloaded during checkpoint reconstruction:
    the complete trained state replaces every parameter, while the recorded
    ``encoder_weights='imagenet'`` value remains validated as metadata.
    """

    configured_path = model_path or os.getenv(MODEL_PATH_ENV) or DEFAULT_MODEL_PATH
    path = Path(configured_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Model weights not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    _validate_checkpoint_metadata(checkpoint, config)
    model = _build_unetplusplus(replace(config, encoder_weights=None))
    model.load_state_dict(_extract_state_dict(checkpoint), strict=True)
    model.to(torch.device(device))
    model.eval()
    return model


def predict_spill(
    image: np.ndarray | torch.Tensor,
    *,
    model: nn.Module | None = None,
    model_path: str | Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    device: str = "cpu",
    config: ModelConfig = ModelConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned float32 probability and uint8 binary HxW masks.

    ``image`` must be one raw SAR array shaped ``(2, H, W)``. No resizing,
    cropping, or padding occurs. Shared preprocessing marks pixels invalid only
    when both raw bands are exactly zero. Their returned probability is forced
    deterministically to 0.0, and they can never be positive in the binary mask.
    """

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1 inclusive")
    if config.in_channels != 2 or config.classes != 1 or config.activation is not None:
        raise ValueError("Inference requires the trained 2-channel, 1-logit configuration")

    normalized, valid_mask = preprocess_sar(image)
    target_device = torch.device(device)
    input_tensor = torch.as_tensor(
        normalized, dtype=torch.float32, device=target_device
    ).unsqueeze(0)
    valid_tensor = torch.as_tensor(
        valid_mask[0], dtype=torch.bool, device=target_device
    )
    active_model = model or load_model(model_path, device=device, config=config)
    active_model.to(target_device).eval()

    with torch.inference_mode():
        logits = active_model(input_tensor)

    expected_shape = (1, 1, input_tensor.shape[-2], input_tensor.shape[-1])
    if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected_shape:
        actual = tuple(logits.shape) if isinstance(logits, torch.Tensor) else type(logits)
        raise ValueError(f"Expected model output {expected_shape}, got {actual}")

    probability = torch.sigmoid(logits)[0, 0].to(dtype=torch.float32)
    probability = torch.where(valid_tensor, probability, 0.0)
    binary = ((probability >= threshold) & valid_tensor).to(torch.uint8)
    return probability.cpu().numpy(), binary.cpu().numpy()


def _run_smoke_test() -> None:
    """Exercise the raw two-band preprocessing and output contract."""

    model = nn.Conv2d(2, 1, kernel_size=1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    image = np.array(
        [[[-32.0, 0.0], [-40.0, -20.0]], [[-20.0, 0.0], [-30.0, -10.0]]],
        dtype=np.float32,
    )
    probability, binary = predict_spill(image, model=model)
    if probability.shape != (2, 2) or binary.shape != (2, 2):
        raise AssertionError("Inference smoke test failed")
    if probability[0, 1] != 0.0 or binary[0, 1] != 0:
        raise AssertionError("Invalid-pixel inference smoke test failed")
    print("Smoke test passed: aligned probability and binary masks are 2x2.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.smoke_test:
        _run_smoke_test()
        return
    parser.error("choose --smoke-test")


if __name__ == "__main__":
    main()

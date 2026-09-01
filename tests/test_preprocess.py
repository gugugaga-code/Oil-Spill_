import numpy as np
import pytest
import torch

from team1_detection.preprocess import INITIAL_PREPROCESSING, preprocess_sar


def test_correct_per_band_normalization() -> None:
    image = np.array([[[-32.133787]], [[-20.273377]]], dtype=np.float32)

    normalized, valid = preprocess_sar(image)

    np.testing.assert_allclose(normalized, 0.0, atol=1e-6)
    np.testing.assert_array_equal(valid, [[[1.0]]])


def test_lower_extremes_are_clipped() -> None:
    image = np.array([[[-100.0]], [[-100.0]]], dtype=np.float32)

    normalized, _ = preprocess_sar(image)

    expected = np.array(
        [
            (INITIAL_PREPROCESSING.lower[0] - INITIAL_PREPROCESSING.mean[0])
            / INITIAL_PREPROCESSING.std[0],
            (INITIAL_PREPROCESSING.lower[1] - INITIAL_PREPROCESSING.mean[1])
            / INITIAL_PREPROCESSING.std[1],
        ],
        dtype=np.float32,
    ).reshape(2, 1, 1)
    np.testing.assert_allclose(normalized, expected, atol=1e-6)


def test_upper_extremes_are_clipped() -> None:
    image = np.array([[[20.0]], [[20.0]]], dtype=np.float32)

    normalized, _ = preprocess_sar(image)

    expected = np.array(
        [
            (INITIAL_PREPROCESSING.upper[0] - INITIAL_PREPROCESSING.mean[0])
            / INITIAL_PREPROCESSING.std[0],
            (INITIAL_PREPROCESSING.upper[1] - INITIAL_PREPROCESSING.mean[1])
            / INITIAL_PREPROCESSING.std[1],
        ],
        dtype=np.float32,
    ).reshape(2, 1, 1)
    np.testing.assert_allclose(normalized, expected, atol=1e-6)


def test_both_band_zero_is_invalid_and_output_is_zero() -> None:
    image = np.array([[[0.0, -30.0]], [[0.0, -20.0]]], dtype=np.float32)

    normalized, valid = preprocess_sar(image)

    np.testing.assert_array_equal(valid, [[[0.0, 1.0]]])
    np.testing.assert_array_equal(normalized[:, 0, 0], [0.0, 0.0])


@pytest.mark.parametrize(
    "image",
    [
        np.array([[[0.0]], [[-20.0]]], dtype=np.float32),
        np.array([[[-30.0]], [[0.0]]], dtype=np.float32),
    ],
)
def test_one_band_only_zero_remains_valid(image: np.ndarray) -> None:
    normalized, valid = preprocess_sar(image)

    assert valid.shape == (1, 1, 1)
    assert valid.dtype == np.float32
    assert valid[0, 0, 0] == 1.0
    assert not np.all(normalized[:, 0, 0] == 0.0)


def test_numpy_input_is_not_modified() -> None:
    image = np.array([[[0.0, -100.0]], [[0.0, 20.0]]], dtype=np.float32)
    original = image.copy()

    preprocess_sar(image)

    np.testing.assert_array_equal(image, original)


def test_tensor_input_returns_float32_tensors_without_modifying_input() -> None:
    image = torch.tensor(
        [[[0.0, -32.133787]], [[0.0, -20.273377]]], dtype=torch.float64
    )
    original = image.clone()

    normalized, valid = preprocess_sar(image)

    assert isinstance(normalized, torch.Tensor)
    assert isinstance(valid, torch.Tensor)
    assert normalized.shape == (2, 1, 2)
    assert valid.shape == (1, 1, 2)
    assert normalized.dtype == torch.float32
    assert valid.dtype == torch.float32
    assert torch.equal(valid, torch.tensor([[[0.0, 1.0]]]))
    assert torch.equal(image, original)


def test_rejects_wrong_shape_and_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="Expected input shape"):
        preprocess_sar(np.zeros((1, 2, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="NaN or infinite"):
        preprocess_sar(np.array([[[np.nan]], [[-20.0]]], dtype=np.float32))

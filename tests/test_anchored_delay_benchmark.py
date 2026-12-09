"""Test the Mackey–Glass example without downloading the benchmark data."""

import numpy as np
import torch

from examples.mackey_glass.anchored_delay_benchmark import (
    AnchoredHistory,
    DelayForecast,
)


def test_reconstruction_preserves_observations():
    """The fine state must pass through the original training observations."""
    observed = 1.0 + 0.1 * np.sin(np.arange(100) / 5)
    reconstruction = AnchoredHistory(observed, substeps=8, passes=3)
    params = np.array([6.5, 0.4, 0.2, 1.0, 10.0])
    history, _ = reconstruction.reconstruct(params)

    np.testing.assert_allclose(history[::8], observed, rtol=0, atol=1e-14)


def test_forecast_ignores_held_out_inputs_and_preserves_initial_state():
    """A constant equilibrium stays fixed without consuming test samples."""
    params = np.array([6.5, 0.4, 0.2, 1.0, 10.0])
    model = DelayForecast(params, np.ones(128), substeps=8)
    zeros = torch.zeros((60, 1), dtype=torch.float64)

    initial = model.history.clone()
    predictions = model(zeros)
    changed = model(torch.full_like(zeros, float("nan")))

    torch.testing.assert_close(predictions, torch.ones_like(zeros), rtol=0, atol=1e-13)
    torch.testing.assert_close(predictions, changed, rtol=0, atol=0)
    torch.testing.assert_close(model.history, initial, rtol=0, atol=0)

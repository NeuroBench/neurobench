"""Fit a Mackey–Glass delay model and replay NeuroBench's autonomous forecast."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from hashlib import file_digest
from importlib.metadata import version
from io import BytesIO, StringIO
import json
from pathlib import Path
from statistics import mean
import tarfile

from neurobench.benchmarks import Benchmark
from neurobench.metrics.static import Footprint
from neurobench.metrics.workload import SMAPE
from neurobench.models import TorchModel
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ARCHIVE_SHA256 = "5e7c2b62a5135b744e7b49f103f58a2d74c70fe2dae67890cd5f93a6110fdf7c"
DATA_REVISION = "0940feefb81e1ed7de10d9823ba838b35776267a"
TRAIN_PAIRS = 750
TEST_POINTS = 750
OFFSETS = tuple(index * 75 // 2 for index in range(30))
NODES, WEIGHTS = np.polynomial.legendre.leggauss(4)
NODES = (NODES + 1) / 2
WEIGHTS /= 2
STENCIL = np.arange(-1, 3)
DIFFERENCES = STENCIL[:, None] - STENCIL
np.fill_diagonal(DIFFERENCES, 1)
MAX_DELAY = 25


def response(signal, scale, exponent):
    return signal / (1 + (signal.clip(0, None) / scale) ** exponent)


def interpolation(positions):
    floors = np.floor(positions).astype(int)
    distances = positions[:, None] - floors[:, None] - STENCIL
    factors = np.tile(distances[:, None, :], (1, len(STENCIL), 1))
    factors[:, np.arange(len(STENCIL)), np.arange(len(STENCIL))] = 1
    return floors[:, None] + STENCIL, (factors / DIFFERENCES).prod(axis=-1)


def initial_fit(train):
    """Use a spline through training observations to initialize the delay fit."""
    time = np.arange(len(train))
    spline = make_interp_spline(time, train, k=7)
    start = np.arange(MAX_DELAY + 1, len(train) - 1)

    def residual(params):
        delay, gain, decay, scale, exponent = params
        force = response(spline(start[:, None] + NODES - delay), scale, exponent)
        estimate = np.exp(-decay) * train[start] + force @ (
            gain * WEIGHTS * np.exp(-decay * (1 - NODES))
        )
        return estimate - train[start + 1]

    bounds = ((3, 0.001, 0.001, 0.4, 2), (MAX_DELAY, 3, 2, 1.6, 20))
    fits = [
        least_squares(residual, (delay, 0.4, 0.2, 1, 8), bounds=bounds, max_nfev=120)
        for delay in (4, 6.5, 10, 15, 20)
    ]
    return min(fits, key=lambda fit: fit.cost).x, bounds


class AnchoredHistory:
    """Reconstruct the state between training observations with anchored integration."""

    def __init__(self, observed, substeps, passes):
        self.observed = observed
        self.substeps = substeps
        self.passes = passes
        self.grid = np.arange((len(observed) - 1) * substeps + 1)
        knots = np.arange(len(observed))
        self.initial = make_interp_spline(knots, observed, k=7)(self.grid / substeps)
        self.progress = np.arange(1, substeps + 1) / substeps
        self.step_differences = np.arange(substeps)[:, None] - np.arange(substeps)

    def reconstruct(self, params):
        delay, gain, decay, scale, exponent = params
        step = 1 / self.substeps
        offsets, interp = interpolation(NODES - delay * self.substeps)
        indices = (self.grid[:-1, None, None] + offsets).clip(0, None)
        weights = step * gain * WEIGHTS * np.exp(-decay * step * (1 - NODES))
        decay_matrix = np.triu(np.exp(decay * self.step_differences * step))
        starting_values = self.observed[:-1, None] * np.exp(-decay * self.progress)
        history = self.initial.copy()

        for _ in range(self.passes):
            delayed = (history[indices] * interp).sum(axis=-1)
            increments = (response(delayed, scale, exponent) @ weights).reshape(
                -1, self.substeps
            )
            estimated = starting_values + increments @ decay_matrix
            errors = self.observed[1:] - estimated[:, -1]
            history[1:] = (estimated + errors[:, None] * self.progress).ravel()
        return history, errors


class DelayForecast(nn.Module):
    """Roll forward from observed training history using only model predictions."""

    def __init__(self, params, history, substeps):
        super().__init__()
        delay, gain, decay, scale, exponent = params
        self.substeps = substeps
        offsets, weights = interpolation(NODES - delay * substeps)
        ring_size = 1 - offsets.min()
        if offsets.max() > 0 or len(history) < ring_size:
            raise ValueError(
                "Observed history does not cover the causal interpolation stencil"
            )
        self.register_buffer("offsets", torch.from_numpy(offsets))
        self.register_buffer("interpolation", torch.from_numpy(weights))
        quadrature = gain / substeps * WEIGHTS * np.exp(-decay / substeps * (1 - NODES))
        self.register_buffer("weights", torch.from_numpy(quadrature))
        self.register_buffer(
            "constants",
            torch.tensor(
                (np.exp(-decay / substeps), scale, exponent), dtype=torch.float64
            ),
        )
        self.register_buffer("history", torch.from_numpy(history[-ring_size:].copy()))

    def forward(self, inputs):
        history = self.history.numpy().copy()
        offsets = self.offsets.numpy()
        interp = self.interpolation.numpy()
        weights = self.weights.numpy()
        retention, scale, exponent = self.constants.numpy()
        size = len(history)
        current_index = size - 1
        prediction = np.empty((len(inputs), 1), dtype=np.float64)
        for row in prediction:
            for _ in range(self.substeps):
                delayed = (history[(current_index + offsets) % size] * interp).sum(
                    axis=-1
                )
                force = response(delayed, scale, exponent)
                next_value = retention * history[current_index] + force @ weights
                current_index = (current_index + 1) % size
                history[current_index] = next_value
            row[0] = history[current_index]
        return torch.from_numpy(prediction)


def fit_forecast(train, substeps, passes):
    params, bounds = initial_fit(train)
    reconstruction = AnchoredHistory(train, substeps, passes)

    def residual(fitted):
        _, errors = reconstruction.reconstruct(fitted)
        return errors[2 * MAX_DELAY :]

    fit = least_squares(residual, params, bounds=bounds, max_nfev=40, gtol=1e-12)
    history, _ = reconstruction.reconstruct(fit.x)
    warmup = history[-(MAX_DELAY + 2) * substeps - 1 :]
    return DelayForecast(fit.x, warmup, substeps), fit.x.tolist(), float(fit.cost)


def read_series(archive, tau):
    with archive.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Unexpected NeuroBench archive SHA-256")
    with tarfile.open(archive) as contents, contents.extractfile(
        f"data/mg_{tau}.npy"
    ) as series:
        return np.load(BytesIO(series.read()), allow_pickle=False)


def evaluate(series, offsets, train_pairs, test_points, substeps, passes):
    rows = []
    for offset in offsets:
        boundary = offset + train_pairs + 1
        train = series[offset:boundary]
        target = torch.from_numpy(
            series[boundary : boundary + test_points, None].copy()
        )
        model, params, train_cost = fit_forecast(train, substeps, passes)
        loader = DataLoader(
            TensorDataset(torch.zeros_like(target), target), batch_size=test_points
        )
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            metrics = Benchmark(
                TorchModel(model), loader, [], [], [[Footprint], [SMAPE]]
            ).run(device="cpu")
        score = metrics["SMAPE"]
        if score is None or not np.isfinite(score):
            raise RuntimeError(f"Invalid forecast score at offset {offset}")
        rows.append(
            {
                "offset": offset,
                "smape": score,
                "fit_parameters": params,
                "train_cost": train_cost,
                "footprint_bytes": metrics["Footprint"],
                "rollout_state_bytes": model.history.numel() * 8,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--substeps", type=int, default=16, choices=(4, 8, 12, 16))
    parser.add_argument("--passes", type=int, default=6, choices=(3, 6, 9))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--validation",
        action="store_true",
        help="Use only the prefix before the first test point",
    )
    mode.add_argument(
        "--future-audit",
        action="store_true",
        help="Score one window after the benchmark test intervals",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    series = read_series(args.archive, 17)
    if args.validation:
        evaluation = "training_prefix_validation"
        offsets, train_pairs, test_points = (0, 50, 100, 150, 200), 350, 200
    elif args.future_audit:
        evaluation = "later_interval_audit"
        offsets, train_pairs, test_points = (
            (OFFSETS[-1] + TEST_POINTS,),
            TRAIN_PAIRS,
            TEST_POINTS,
        )
    else:
        evaluation = "public_benchmark"
        offsets, train_pairs, test_points = OFFSETS, TRAIN_PAIRS, TEST_POINTS
    if len(series) < max(offsets) + train_pairs + 1 + test_points:
        raise ValueError("Series is shorter than the requested evaluation windows")
    with threadpool_limits(limits=1):
        rows = evaluate(
            series, offsets, train_pairs, test_points, args.substeps, args.passes
        )
    result = {
        "dataset": "NeuroBench/mackey_glass",
        "revision": DATA_REVISION,
        "archive_sha256": ARCHIVE_SHA256,
        "data_license": "CC BY 4.0",
        "tau": 17,
        "equation_family_prior": True,
        "evaluation": evaluation,
        "split_unit": "Chronological window; each fit uses only that window's observed prefix",
        "held_out_unit": "Autonomous suffix of each window; shifted windows overlap",
        "train_pairs": train_pairs,
        "test_points": test_points,
        "substeps": args.substeps,
        "reconstruction_passes": args.passes,
        "mean_smape": mean(row["smape"] for row in rows),
        "mean_model_footprint_bytes": mean(row["footprint_bytes"] for row in rows),
        "neurobench_ops_scope": "Custom interpolation and integration; synaptic operations are unavailable",
        "packages": {
            name: version(name)
            for name in ("neurobench", "torch", "numpy", "scipy", "threadpoolctl")
        },
        "windows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Mean sMAPE {result['mean_smape']:.9f} across {len(rows)} windows", flush=True
    )


if __name__ == "__main__":
    main()

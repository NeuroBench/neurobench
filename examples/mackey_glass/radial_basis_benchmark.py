"""Benchmark a learned Gaussian autoregressor on the official Mackey–Glass windows."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from statistics import mean
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from neurobench.benchmarks import Benchmark
from neurobench.metrics.static import Footprint
from neurobench.metrics.workload import SMAPE
from neurobench.models import TorchModel


DATA_REVISION = "0940feefb81e1ed7de10d9823ba838b35776267a"
DATA_SHA256 = "5e7c2b62a5135b744e7b49f103f58a2d74c70fe2dae67890cd5f93a6110fdf7c"
VALIDATION = ((361, 180), (541, 210))
LAGS = (8, 16)
WIDTHS = (0.5, 1.25, 3.0)
ALPHAS = (1e-10, 1e-6, 1e-3)


@dataclass(frozen=True)
class RadialBasis:
    centers: np.ndarray
    inverse_width_squared: float
    weights: np.ndarray
    limit: float

    def forecast(self, history, count):
        lags = self.centers.shape[1]
        values = np.empty(lags + count)
        values[:lags] = history[-lags:]
        for end in range(lags, len(values)):
            window = values[end - lags:end].reshape(1, -1)
            distances = cdist(window, self.centers, "sqeuclidean")[0]
            change = np.exp(-distances * self.inverse_width_squared) @ self.weights
            values[end] = min(max(values[end - 1] + change, 0.0), self.limit)
        return values[lags:]


def kernel_fits(train, lags, width):
    windows = np.lib.stride_tricks.sliding_window_view(train, lags + 1)
    centers = np.ascontiguousarray(windows[:, :-1])
    target = windows[:, -1] - centers[:, -1]
    inverse_width_squared = 0.5 / (lags * (width * max(train.std(), 1e-12)) ** 2)
    gram = np.exp(-cdist(centers, centers, "sqeuclidean") * inverse_width_squared)
    eye = np.eye(len(centers))
    for alpha in ALPHAS:
        weights = solve(gram + alpha * eye, target, assume_a="pos")
        yield alpha, RadialBasis(centers, inverse_width_squared, weights, 2 * train.max())


def select_fit(train, shapes, fit):
    errors = {}
    for end, size in VALIDATION:
        observed, target = train[:end], train[end:end + size]
        for lags in LAGS:
            for shape in shapes:
                for alpha, model in fit(observed, lags, shape):
                    predicted = model.forecast(observed, size)
                    distance = 2 * np.abs(predicted - target) / (np.abs(predicted) + np.abs(target))
                    errors.setdefault((lags, shape, alpha), []).append(100 * distance.mean())
    selected = min(errors, key=lambda key: (mean(errors[key]), key))
    return selected, [float(error) for error in errors[selected]]


class Forecast(nn.Module):
    """Register all inference parameters and the initial history for Footprint."""

    def __init__(self, model, observed):
        super().__init__()
        self.register_buffer("centers", torch.from_numpy(model.centers))
        self.register_buffer("weights", torch.from_numpy(model.weights))
        self.register_buffer("settings", torch.tensor([model.inverse_width_squared, model.limit], dtype=torch.float64))
        self.register_buffer("initial_history", torch.from_numpy(observed[-model.centers.shape[1]:].copy()))

    def forward(self, inputs):
        inverse_width_squared, limit = self.settings.tolist()
        model = RadialBasis(self.centers.numpy(), inverse_width_squared, self.weights.numpy(), limit)
        return torch.from_numpy(model.forecast(self.initial_history.numpy(), len(inputs))[:, None])


def evaluate(dataset):
    train_input, train_target = dataset[dataset.ind_train]
    observed = torch.cat((train_input[0, -1], train_target.reshape(-1))).numpy()
    (lags, width, alpha), validation = select_fit(observed, WIDTHS, kernel_fits)
    fitted = dict(kernel_fits(observed, lags, width))[alpha]
    model = Forecast(fitted, observed)
    _, targets = dataset[dataset.ind_test]
    loader = DataLoader(TensorDataset(torch.zeros_like(targets), targets), batch_size=len(targets))
    metrics = Benchmark(TorchModel(model), loader, [], [], [[Footprint], [SMAPE]]).run(device="cpu")
    if metrics["SMAPE"] is None or not np.isfinite(metrics["SMAPE"]):
        raise ValueError("The forecast score is invalid.")
    return {
        "lags": lags,
        "width": width,
        "alpha": alpha,
        "validation_smape": validation,
        "test_smape": float(metrics["SMAPE"]),
        "footprint_bytes": metrics["Footprint"],
    }


def run(archive, audit_offset=None):
    from neurobench.datasets import MackeyGlass

    with archive.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != DATA_SHA256:
            raise ValueError("Unexpected Mackey–Glass archive checksum.")
    rows = []
    torch.set_num_threads(1)
    offsets = [int(index * 0.5 * 75) for index in range(30)]
    with TemporaryDirectory(prefix="neurobench-mg-") as tmp, threadpool_limits(limits=1):
        path = Path(tmp) / "mg_17.npy"
        with tarfile.open(archive) as contents, contents.extractfile("data/mg_17.npy") as source:
            path.write_bytes(source.read())
        if audit_offset is not None:
            series = np.load(path, allow_pickle=False)
            if audit_offset < offsets[-1] + 750 or audit_offset + 1501 > len(series):
                raise ValueError("All audit forecast targets must follow the public windows.")
            offsets = [audit_offset]
        for offset in offsets:
            dataset = MackeyGlass(
                file_path=str(path), tau=17, start_offset=offset, bin_window=1,
                pts_per_lyaptime=75, traintime=10, testtime=10, download=False,
            )
            rows.append({"offset": offset, **evaluate(dataset)})
    return {
        "dataset": "NeuroBench/mackey_glass",
        "revision": DATA_REVISION,
        "data_license": "CC BY 4.0",
        "archive_sha256": DATA_SHA256,
        "tau": 17,
        "protocol": "750 chronological pairs, then 750 autonomous forecast points. Windows fit independently.",
        "audit_offset": audit_offset,
        "validation_folds_end_and_size": VALIDATION,
        "lag_candidates": LAGS,
        "width_candidates": WIDTHS,
        "ridge_alphas": ALPHAS,
        "packages": {name: version(name) for name in ("neurobench", "numpy", "scipy", "torch", "threadpoolctl")},
        "mean_smape": mean(row["test_smape"] for row in rows),
        "mean_footprint_bytes": mean(row["footprint_bytes"] for row in rows),
        "windows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-offset", type=int)
    args = parser.parse_args()
    result = run(args.archive, args.audit_offset)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f'sMAPE {result["mean_smape"]:.10f}, mean footprint {result["mean_footprint_bytes"]:.1f} bytes')


if __name__ == "__main__":
    main()

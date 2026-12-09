Mackey Glass Prediction Benchmark
=======================================================================
The Mackey Glass prediction benchmark task tests a model's autoregressive prediction capability of a chaotic system.
More information is available in the MG_tutorial notebook and associated scripts `esn_benchmark.py` and `lstm_benchmark.py`.
The task script and infrastructure were built by Denis Kleyko and Younes Bouhadjar.

## Notice
Due to the underlying arithmetic solvers used in integration to produce the Mackey Glass time series, the dataset should be downloaded and used as-is, rather than reproduced on a different machine. The associated MackeyGlass NeuroBench dataset should automatically download the data.

## Delay model with observed training history

This example uses the published Mackey–Glass equation as a model prior. It estimates the delay, gain, decay, response scale, and exponent from the observations in each training window. It reconstructs the state between training observations on a finer grid. At each observed sample, reconstruction passes through the observed value. The forecast then starts from the reconstructed history and feeds back its own predictions.

The benchmark uses the released `tau=17` trajectory and the 30 offsets in `lstm_benchmark.py`. Each offset has 750 training input–target pairs, including the observed boundary sample at the last training target. The model then predicts the next 750 samples. The windows overlap. Each fit runs independently. The submitted settings were selected on five shorter windows that end before the first public test target. Earlier exploratory models used the same public benchmark windows. [Settings and validation scores](anchored_delay_selection.json)

The mean score is **0.0215 sMAPE**. The NeuroBench footprint is **1,160 bytes** of registered coefficients and initial history. The CPU implementation uses an additional 848-byte mutable copy of the history during rollout. It uses 16 internal steps per sample, with four quadrature nodes and four interpolation taps per node. Synaptic operations and sparsity are marked `N/A` because the implementation uses custom numerical operations. [Per-window results](anchored_delay_results.json)

### Replay

Use Python 3.13 and the following package versions. The example uses the pre-generated series and requires no delay-equation solver package.

```sh
python -m pip install neurobench==2.4.0 torch==2.15.0 torchaudio==2.11.1 numpy==2.5.5 scipy==1.18.1 threadpoolctl==3.8.0
```

Download `data.tar.gz` from the pinned dataset release. The example checks the SHA-256 before loading the data. The dataset uses CC BY 4.0. [NeuroBench dataset release](https://huggingface.co/datasets/NeuroBench/mackey_glass/tree/0940feefb81e1ed7de10d9823ba838b35776267a)

Run this command from the repository root.

```sh
python -m examples.mackey_glass.anchored_delay_benchmark --archive data.tar.gz --output anchored_delay_replay.json
```

Add `--validation` to replay a training-prefix validation setting. Add `--future-audit` to test one subsequent, non-overlapping forecast interval of the same sequence. The audit uses a separate fit and does not enter the leaderboard score.

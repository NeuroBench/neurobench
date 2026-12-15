# Mackey–Glass forecast with a Gaussian kernel

The model predicts the next change in the series with ridge regression on Gaussian similarities to training windows. It adds the predicted change to the last value and clips the forecast between zero and twice the maximum training value. During the forecast it feeds back its predictions. The model learns its prediction rule from the released observations.

## Results

| Evaluation | Mean sMAPE | Mean footprint |
| --- | ---: | ---: |
| Public NeuroBench windows | 2.9281148145 | 67,534.4 bytes |
| Later interval from the same series | 0.0502740705 | 53,576 bytes |

The public result uses the 30 `tau=17` windows from the upstream LSTM example. Every window uses 750 chronological train pairs and 750 test targets. The offsets advance by half a Lyapunov time and the windows overlap. Two chronological forecast folds inside each training window select the lag count, kernel width, and ridge penalty. The runner refits on the full training portion before scoring the test portion. We screened other model families with the same public windows before running this model.

The later result starts its training window at index 1837. All of its forecast targets follow the final public window. It uses the same released sequence and stays outside the leaderboard average. [Public per-window results](radial_basis_official.json) · [Later interval](radial_basis_later_interval.json)

The NeuroBench harness measures mean sMAPE and the registered inference data. Footprint includes the Gaussian centers, coefficients, clipping and width constants, and initial history. That number excludes temporary arrays for distance calculations and forecast outputs. The NumPy and SciPy operations run outside the harness's layer hooks. The sparsity and synaptic operation fields use N/A.

## Replay

Download `data.tar.gz` from the [pinned NeuroBench release](https://huggingface.co/datasets/NeuroBench/mackey_glass/tree/0940feefb81e1ed7de10d9823ba838b35776267a). The series uses CC BY 4.0. The runner checks the archive's SHA-256 before it loads the original data. Run these commands from the directory containing the script. The reference environment used Python 3.13, PyTorch 2.15.0 CPU, and `jitcdde` 1.8.3.

```sh
python -m pip install 'neurobench[mackey-glass]==2.4.0' numpy==2.5.5 scipy==1.18.1 torch==2.15.0 threadpoolctl==3.8.0 jitcdde==1.8.3
python radial_basis_benchmark.py --archive data.tar.gz --output radial_basis_replay.json
python radial_basis_benchmark.py --archive data.tar.gz --audit-offset 1837 --output radial_basis_audit_replay.json
```

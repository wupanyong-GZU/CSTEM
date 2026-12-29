# CSTEM

Official PyTorch implementation of CSTEM, a dual-branch spatiotemporal and frequency-domain model for long-term traffic forecasting.

[中文说明](README.zh-CN.md) · [MIT license](LICENSE)

CSTEM forecasts traffic flow or speed at multiple locations. Its time-domain branch uses overlapping patches, temporal convolutions at three scales and a graph learned from node embeddings. Calendar and node features help route each patch to two of four conditional experts alongside a shared expert. A second branch filters the history in the Fourier domain. A learned scalar gate adds its forecast to the time-domain prediction.

This repository contains the full CSTEM model, a single training and evaluation entry point, and CPU tests. Datasets and trained weights are supplied separately by the user.

## Quick start

Run from the repository root with Python 3.10 or newer. The CPU tests were run with Python 3.12, PyTorch 2.14 and NumPy 2.4. For GPU training, install a CUDA build of PyTorch compatible with your system.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests train on a small generated series, save the best weights and verify that reloading them gives the same metrics. They need no downloads after installation.

### Use the model directly

```python
import torch
from cstem import CSTEMConfig, CSTEMModel
from cstem.data import calendar

cfg = CSTEMConfig(enc_in=8, seq_len=96, pred_len=192, time_interval_minutes=5)
model = CSTEMModel(cfg).eval()
history = torch.randn(2, 96, 8)
marks = torch.from_numpy(calendar(96, 5))[None].expand(2, -1, -1)
with torch.no_grad():
    forecast = model(history, marks)
assert forecast.shape == (2, 192, 8)
```

For trained inference, standardize history with the training mean and standard deviation. Restore forecasts with `forecast * std + mean`. The model accepts separate marks of shape `[B,L,2]` or `[B,L,N,2]`, or packed input `[B,L,N,3]`. It only uses historical observations and marks. The default graph requires no adjacency file. To supply a graph explicitly, call `model.model.set_adjacency(matrix)` with a finite nonnegative `[N,N]` matrix.

## Data

Use regularly sampled, time-ordered, finite values. Keep the node order fixed. Choose one format.

- **NumPy archive** with key `data` of shape `[T,N]` and optional `marks` of shape `[T,2]`. Save with `np.savez("traffic.npz", data=values, marks=marks)`.
- **Converted binary** with a row-major float32 or float64 `data.dat` and a neighboring `desc.json`. For example, use `{"shape":[17856,170,3],"time_interval_minutes":5}` for the converted PEMS08 series.

Both formats also accept `[T,N,1]` or `[T,N,3]`. The three channels must be **signal, daily slot / slots per day, weekday / 7**. Calendar marks are shared across nodes. For raw files containing flow, occupancy and speed, select the desired signal first. Do not pass occupancy or speed as calendar marks.

For unmarked series, the loader assumes equally spaced samples from midnight. Day zero defaults to Monday. Set `--start-weekday` from 0 to 6 or supply explicit marks for other starting times and gaps in the calendar. Set `--interval` in minutes when metadata is missing. The fallback is 5 minutes.

| Dataset | Time steps | Nodes | Minutes | Signal |
| --- | ---: | ---: | ---: | --- |
| PEMS04 | 16,992 | 307 | 5 | Flow |
| PEMS08 | 17,856 | 170 | 5 | Flow |
| METR-LA | 34,272 | 207 | 5 | Speed |
| ChengDuCity | 17,280 | 524 | 10 | Speed |

## Train and evaluate

Use a new output directory for each run. The first two commands train and then independently retest the same model. The third illustrates the archived ChengDuCity 192-step learning rate and seed.

```bash
python train.py --data data/PEMS08/data.dat --horizon 96 --output outputs/pems08-h96
python train.py --data data/PEMS08/data.dat --evaluate outputs/pems08-h96
python train.py --data data/ChengDu_City/data.dat --interval 10 --horizon 192 --lr 0.003 --seed 12 --output outputs/chengdu-h192
python train.py --help
```

The default device is CUDA when available, otherwise CPU. Set `--device cpu` or `--device cuda:0` to choose explicitly. Lower `--batch-size` if memory is limited. Evaluation reads the saved configuration and expects the original dataset, including its calendar and node order.

| Setting | Default |
| --- | --- |
| History and horizon | 96 and 96. Run 96, 192, 336 and 720 separately |
| Patch length, stride, right padding | 16, 8, 8 |
| Signal and identity dimensions | 64 and 16 |
| Expert layers and temporal mixers | 2 each |
| Neighbors, spectral rank, frequency scale | 8, 4, 0.05 |
| Optimizer | AdamW, learning rate 0.0001, zero weight decay |
| Schedule | Halve every 25 epochs, up to 100 epochs |
| Selection | Lowest validation MAE, patience 15 |
| Training and evaluation batch sizes | 64 each |
| Seed and dropout | 2023 and 0.1 |

These are starting settings. Individual archived runs used different seeds and learning rates. The commands do not guarantee exact reproduction of every reported score.

### Protocol and files

- Split the series chronologically into 60% training, 20% validation and 20% test. Build stride-one windows entirely within each split. Fit one global mean and standard deviation on the training signal only.
- Minimize MAE in original units. During training, `AuxiliaryLossBridge` propagates the load-balancing and router regularization gradients automatically. Do not add them a second time.
- Compute MAE, RMSE and MAPE for each forecast step within each test batch, weight batches by their element counts, then average steps. MAPE is a fraction over positive targets with denominator `target + 0.001`. An empty mask contributes zero. Keep `--eval-batch-size` fixed for comparisons because batch boundaries affect RMSE and MAPE.
- Each training run writes `best.pt`, `config.json`, `validation.json`, `metrics.json` and `per_step.csv`. The CSV starts at forecast step 1. Evaluation prints metrics without changing the saved run.

## Code

| File | Role |
| --- | --- |
| [model.py](cstem/model.py) | Configuration, backbone and gated fusion |
| [patches.py](cstem/patches.py) | Patch embeddings, mixers and projection |
| [experts.py](cstem/experts.py) | Temporal and spatial context, sparse routing and auxiliary gradients |
| [spectral.py](cstem/spectral.py) | Parallel filters, spectral correction and forecast head |
| [data.py](cstem/data.py) and [metrics.py](cstem/metrics.py) | Input windows, scaling and evaluation |
| [train.py](train.py) | Training, early stopping and checkpoint evaluation |

## License

CSTEM is released under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the original forecasting framework.

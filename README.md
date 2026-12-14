# MPF · Moment-Preserving Forecaster

PyTorch implementation of **Learning the Shape of Predictive Distributions in Multivariate Time Series Forecasting**.

MPF predicts a marginal distribution for every variable and lead from a 96-step history. The model first estimates a mean and a standard deviation. A 163-parameter network then fits two Gaussian components under constraints that preserve both moments. This lets us measure what changes when a forecast assigns different probabilities to the tails while giving exactly the same point prediction.

In the first Jena Weather test window, the four-hour temperature forecast has a mean of 4.38 °C and a standard deviation of 2.14 °C. A single Gaussian assigns a 2.01% probability to a temperature below freezing. MPF assigns 3.90%. Run [example.py](example.py) to reproduce this forecast.

## Quick start

All 15 fitted models are in [weights](weights). Each NumPy archive contains named tensors for one dataset and forecast length. [settings.json](settings.json) records the configuration, selected epoch, split sizes and SHA-256 digest for each archive.

```bash
git clone https://github.com/QipengW/MPF.git
cd MPF
python -m pip install -r requirements.txt
python -m unittest -v
```

The tests use synthetic windows. They load all 15 archives, check the analytical score against numerical integration, verify the moments and quantiles, and check that both teachers predict the same timestamps. No benchmark files are needed for these tests.

The reference environment used Python 3.8.20, PyTorch 2.4.1 with CUDA 12.1, NumPy 1.24.1 and pandas 2.0.3. Install the PyTorch build appropriate for your hardware. The provided implementation uses CPU when CUDA is unavailable. The reference runs used CUDA with BF16 autocast for the location and scale model. Hardware, batch size and precision can affect the last few digits.

## Inference on standardized windows

```python
import torch
from mpf import load_pretrained
from distribution import quantile
from series import DEVICE

model = load_pretrained("Weather_96")
history = torch.zeros((2, 96, 21), device=DEVICE)  # replace with standardized observations
origin = torch.tensor([42156, 42157], device=DEVICE)
with torch.inference_mode():
    mean, sd, mixture = model(history, origin)
    lo, hi = quantile(0.05, mixture), quantile(0.95, mixture)
print(mean.shape)  # torch.Size([2, 96, 21])
```

`origin` is the zero-based row index of the **first predicted step** in the original series. The first input row is `origin - 96`. Supply the same channel order and training-set normalization used to fit the model. The catchment model indexes a fitted calendar, so use dates inside its stored range. Each tensor in `mixture` has shape `[batch, horizon, channels]`. The tuple contains the first component probability, both component means and both component standard deviations, in that order.

## Data

Keep the following inputs under `data/`, or pass `--data PATH` to the training and evaluation commands. The repository contains fitted parameters and aggregate metrics. Obtain raw observations from the original providers under their respective terms.

| Setting prefix | Input | Observations | Variables | Source |
| --- | --- | ---: | ---: | --- |
| Traffic | `traffic.csv` | 17,544 | 862 | [Hourly road occupancy](https://huggingface.co/datasets/thuml/Time-Series-Library/blob/ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a/traffic/traffic.csv) |
| Geoscience | `Geoscience.npz` | 18,993 | 4 | [CAMELS-GB v2](https://doi.org/10.5285/9a46d428-958f-4ac1-86eb-94eee70c0955), Thames at Kingston, gauge 39001 |
| Weather | `weather.csv` | 52,696 | 21 | [Jena Weather in the Autoformer benchmark](https://github.com/thuml/Autoformer#usage) |
| ECG | `ECG.npz` | 72,200 | 2 | [MIT-BIH Arrhythmia Database 1.0.0](https://physionet.org/content/mitdb/1.0.0/) |
| Electricity | `electricity.csv` | 26,304 | 321 | [Hourly load series](https://huggingface.co/datasets/thuml/Time-Series-Library/blob/ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a/electricity/electricity.csv) |

For CAMELS-GB, download the [daily catchment CSV](https://catalogue.ceh.ac.uk/datastore/eidchub/9a46d428-958f-4ac1-86eb-94eee70c0955/Catchment_Timeseries/hydro-meteorological/daily/camels_gb_v2_hydromet_daily_timeseries_39001_19701001-20220930.csv) and pass its path to the preparation script. For ECG, the preparation script fetches the official recordings, checks their digests and extracts one-second log band power from MLII and V1. Each script writes its output under `data/`.

```bash
python prepare_camels.py path/to/daily_station_39001.csv
python prepare_ecg.py
```

[series.py](series.py) checks the source CSV digests. It fits normalization on the first 60% of observations, uses the next 20% for validation and reserves the last 20% for testing. Targets lie wholly within one partition. A history may use the preceding partition. For ECG, the split is chronological within each subject and windows stay inside one recording. Records 201 and 202 share a subject. Weather values coded as −9999 are filled from the past for input and masked in the loss and scores.

## Evaluation

```bash
python example.py
python evaluate.py Weather_96 --bootstrap
python evaluate.py all --bootstrap
```

The last command prints one JSON record per setting. For a smaller device, use `--batch 4`. The bootstrap pairs forecasts at identical origins, draws 10,000 samples of circular blocks of length twice the total input and output length, and resamples whole participants for ECG. Its intervals describe test-case uncertainty for a fixed model.

| Dataset | CRPS, 96 | CRPS, 192 | CRPS, 336 | Mean reduction vs. matched Gaussian |
| --- | ---: | ---: | ---: | ---: |
| Traffic | 0.204 | 0.212 | 0.217 | 0.82% |
| CAMELS-GB | 0.348 | 0.359 | 0.359 | 2.79% |
| Jena Weather | 0.196 | 0.231 | 0.264 | 3.22% |
| MIT-BIH ECG | 0.346 | 0.355 | 0.366 | 0.93% |
| Electricity | 0.173 | 0.184 | 0.199 | 0.70% |

The mean relative reduction in CRPS across 15 settings was **1.69%**. Twelve paired intervals excluded zero. The three ECG intervals included zero. The central 90% intervals narrowed from 1.449 to 1.382 standardized units on average, and empirical coverage fell from 88.09% to 86.48%.

- [Benchmark scores](results/benchmark.csv) include per-setting scores, coverage, width, paired intervals and four output controls. Coverage is a fraction. Relative changes and interval endpoints are percentages.
- [Comparison table](results/comparison.csv) reports 12 point baselines and MPF, followed by the four probabilistic forecasts. MPF ranked first in 24 and second in two of 30 MSE and MAE comparisons. Mean ranks use unrounded scores. The two MPF outputs share the same point forecasts.
- MPF used seed 42. Baseline entries aggregate three seeds in 129 settings and one seed in 51 settings. The table includes 41 shorter baseline schedules. This repository trains and evaluates MPF. The baseline rows are archived results.

## Distribution and interval checks

```bash
python mechanism.py
python intervals.py all
```

[mechanism.py](mechanism.py) integrates a two-prefix example with a known conditional distribution. The rarer prefix occurs with probability 0.10. Weighting by realized improvement increases its normalized weight to 0.3131 and reverses the teacher's preference between a mixture and its matched Gaussian.

The per-origin comparison first averages the scores of valid variables and leads at each forecast origin. The mean fraction of origins at which MPF beats the matched Gaussian is 82.98% across the 15 settings. The paired bootstrap accounts for overlap between windows.

[intervals.py](intervals.py) computes probability integral transforms on the validation split already used for model selection and shape fitting. For each of the two distributions, it estimates two quantiles of these transforms in 65,536 bins. All settings are fitted before test evaluation. Only the two interval endpoints change. The original density, CRPS and point forecasts stay fixed. The script writes results to `runs/intervals/`.

| 90% interval | Coverage | Mean absolute error in coverage (pp) | Width | Interval score |
| --- | ---: | ---: | ---: | ---: |
| Gaussian | 88.09% | 2.38 | 1.449 | 2.477 |
| Gaussian with adjusted endpoints | 89.31% | 0.69 | 1.496 | 2.384 |
| MPF | 86.48% | 3.92 | 1.382 | 2.413 |
| MPF with adjusted endpoints | 89.32% | 0.79 | 1.536 | 2.388 |

The [complete interval results](results/intervals.csv) give all 60 rows. The interval score is width plus 20 times the distance of an observation outside the interval. Lower scores are better. These validation-based adjustments were evaluated after the original benchmark on the same test folds.

## Training

```bash
python train.py Weather_96 --epochs 2000
python evaluate.py Weather_96 --weights runs/Weather_96.npz
```

Each setting has a fixed model configuration. The trainer uses Adam at 0.001 and selects the lowest validation MSE at epoch 1, every 25 epochs and the last epoch. For a pipeline check, use `--epochs 1 --out runs/smoke`. This also shortens teacher training. The supplied weights come from the full training protocol.

**Supervision.** Only Weather_96 retained the prefix teacher in validation. Two local models observe 96 steps ending 12 steps apart. Their positive fractional score difference trains a weight predicted from the original history. The two teachers use earlier training windows, and the transfer loss applies to later training windows. All deployment paths use the original history and known sampling position.

**Distribution.** After selecting the checkpoint, MPF freezes its forecasts and fits the shape network on the validation partition. It uses up to 1,048,576 stratified targets, 600 Adam updates at 0.003 and batches of 4,096. The code also fits constant and symmetric mixtures, a rescaled Gaussian, and a mixture with a separately fitted scale. All reported MPF predictions use the moment-preserving output. Earlier benchmark results informed development. The table uses the same benchmark splits throughout.

## Implementation

| File | Role |
| --- | --- |
| [mpf.py](mpf.py) | Prediction API, weight integrity checks and tensor loading with pickle disabled |
| [backbones.py](backbones.py), [local.py](local.py), [mixers.py](mixers.py) | Seasonal, hydrological, local and fused location and scale models |
| [teacher.py](teacher.py) | Aligned teacher windows, gain regression targets and smoothed CDF distance |
| [distribution.py](distribution.py), [calibration.py](calibration.py) | Moment constraints, exact mixture CRPS, quantiles and validation fitting |
| [train.py](train.py), [evaluate.py](evaluate.py) | Independent fitting and evaluation commands |

The fused predictors use the channel and phase embeddings of [EMAformer](https://github.com/PlanckChang/EMAformer) and the series-core pooling operation of [SOFTS](https://github.com/Secilia-Cxy/SOFTS) in the settings identified in the configuration file. Please credit the original methods and dataset providers when using these experiments.

## What information determines the forecast shape?

Run `python shape_comparisons.py --data data` to fit four outputs on identical validation draws and score them at the original test origins. The script reuses any fitted output archives in its output directory. Supply a fresh `--out` directory for another fit. The comparison uses seed 42, 600 Adam updates at 0.003, 4,096 observations per update and a separate gradient norm limit of one per output. It leaves all supplied checkpoints intact.

[Paired scores](results/shape_comparisons.csv) report four fits and the saved MPF output evaluated on the same device. Each output uses the same 16-unit hidden layer architecture. Restricted masks the last-observation deviation and the two window-scale features. Atoms fits 19 equally weighted support points, recentered and rescaled at each prediction. Free estimates a location shift in units of the supplied scale and a log scale multiplier as two extra outputs. Paired refits MPF with the full input. The free output can change point forecasts. Its MSE, MAE and absolute change in forecast mean are included in the file. Gain is 100 times one minus the ratio of the paired CRPS to the comparator CRPS. Intervals use the original paired block or subject bootstrap.

The history features lower CRPS in 14 of 15 settings. Both moment-preserving families improve on the matched Gaussian in all 15. The two-component model beats the discrete distribution in nine. Letting both moments change reduces CRPS in ten settings. The [sensitivity checks](results/sensitivity.csv) use the first eligible origin in each consecutive run and stride 96 plus the horizon within each setting. They also compare the Gaussian and mixture at the same refitted scale.

## Jena temporal extension

Get the original Beutenberg archive files `mpi_roof_2020a.zip`, `mpi_roof_2021a.zip` and `mpi_roof_2021b.zip` from the [Max Planck Institute for Biogeochemistry](https://www.bgc-jena.mpg.de/wetter/weather_data.html) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep them in the data directory with weather.csv. The 2020 archive checks the station and column order. The two 2021 files supply all input and forecast windows, using the 2020 training statistics and continuing the observation index.

```bash
python check_jena.py --data data --archives data
python thresholds.py --data data --archives data
```

The [frozen forecasts](results/jena_2021.csv) cover all three horizons. The [threshold analysis](results/thresholds.csv) evaluates the 24th lead of the 96-step model. Events use the recorded temperatures at or below 0, 3 and 7 degrees Celsius. The paired intervals are pointwise. The 2021 analyses use the same 52,369 origins for the 96-step model.

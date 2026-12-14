"""Brier scores for the three temperature thresholds and lead shown in Figure 1.

Uses the fixed Weather_96 model, original 2020 normalization, and all 52,369
rolling windows from the 2021 Jena archive used in check_jena.py. This is a
follow-up diagnostic. A positive Brier difference favors the mixture.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from check_jena import HERE, REPO, read_data
from distribution import seed
from mpf import load_pretrained
from series import DEVICE, SETTINGS, Series


KEY = "Weather_96"
HORIZON = 96
HISTORY = 96
LEAD = 24  # steps from the last observed input, i.e. four hours
TEMP = 1  # T (degC)
THRESHOLDS = np.array([0, 3, 7], dtype=np.int64)
N_BOOT = 10000
BLOCK = 2 * (HISTORY + HORIZON)
BOOT_SEED = 4042 + list(SETTINGS).index(KEY)


def recorded_temperatures(folder):
    # Read the raw measurements directly. Inverting a float32 standardization
    # can push a reported value exactly at a threshold across that threshold.
    frames = [
        pd.read_csv(folder / f"mpi_roof_2021{x}.zip", encoding="latin1")
        for x in ("a", "b")
    ]
    data = pd.concat(frames, ignore_index=True)
    stamps = pd.to_datetime(data.pop("Date Time"), format="%d.%m.%Y %H:%M:%S")
    assert data.columns[TEMP] == "T (degC)"
    temp = data["T (degC)"].to_numpy(dtype=np.float64)
    assert np.isfinite(temp).all() and np.all(temp != -9999)
    rounded = np.rint(100 * temp).astype(np.int64)
    np.testing.assert_allclose(temp, rounded / 100, rtol=0, atol=1e-10)
    return stamps, rounded


def paired_intervals(scores):
    """Paired circular blocks at common origins for all three thresholds."""
    n = len(scores)
    rng = np.random.default_rng(BOOT_SEED)
    lengths = np.full(math.ceil(n / BLOCK), BLOCK, dtype=int)
    lengths[-1] = n - BLOCK * (len(lengths) - 1)
    assert lengths.sum() == n
    cum = np.vstack([np.zeros((1, scores.shape[1])), np.cumsum(
        np.concatenate([scores, scores[:BLOCK]], axis=0), axis=0)])
    means = []
    for k in range(0, N_BOOT, 100):
        starts = rng.integers(0, n, size=(min(N_BOOT-k, 100), len(lengths)))
        means.append((cum[starts + lengths] - cum[starts]).sum(1) / n)
    return np.percentile(np.concatenate(means), [2.5, 97.5], axis=0)


@torch.inference_mode()
def evaluate(data, archives):
    seed()
    z, valid, offset = read_data(archives, data)
    reference = Series("Weather", HORIZON, data)
    stamps, recorded = recorded_temperatures(archives)
    assert len(recorded) == len(z) and valid[:, TEMP].all()
    center = reference.mean[TEMP].double().cpu()
    scale = reference.std[TEMP].double().cpu()
    np.testing.assert_allclose(
        (z[:, TEMP].cpu().double() * scale + center).numpy(),
        recorded / 100, rtol=0, atol=1e-5)
    cuts = (torch.as_tensor(THRESHOLDS, dtype=torch.float64) - center) / scale
    model = load_pretrained(KEY)
    origins = torch.arange(HISTORY, len(z) - HORIZON + 1, device=DEVICE)
    assert len(origins) == 52369
    history = torch.arange(-HISTORY, 0, device=DEVICE)
    rows = []
    for t in origins.split(SETTINGS[KEY]["batch"]):
        x = z[t[:, None] + history]
        mu, sd, mixture = model(x, t + offset)
        rows.append(torch.stack([v[:, LEAD - 1, TEMP] for v in (mu, sd, *mixture)], 1))
    params = torch.cat(rows).double().cpu()
    assert torch.isfinite(params).all()
    mu, sd, p, m1, m2, s1, s2 = params.split(1, dim=1)
    assert (p > 0).all() and (p < 1).all() and (sd > 0).all()
    assert (s1 > 0).all() and (s2 > 0).all()
    torch.testing.assert_close(p * m1 + (1 - p) * m2, mu, rtol=1e-5, atol=1e-6)
    var = p * (s1.square() + (m1 - mu).square()) + (1 - p) * (s2.square() + (m2 - mu).square())
    torch.testing.assert_close(var, sd.square(), rtol=1e-5, atol=1e-6)
    gaussian = torch.special.ndtr((cuts - mu) / sd).numpy()
    mpf = (p * torch.special.ndtr((cuts - m1) / s1)
           + (1 - p) * torch.special.ndtr((cuts - m2) / s2)).numpy()
    indices = origins.cpu().numpy() + LEAD - 1
    assert (stamps.iloc[indices].to_numpy() -
            stamps.iloc[indices - LEAD].to_numpy() == np.timedelta64(4, "h")).all()
    temp = recorded[indices, None]
    event = temp <= 100 * THRESHOLDS
    loss_g = (gaussian - event) ** 2
    loss_m = (mpf - event) ** 2
    diff = loss_g - loss_m
    low, high = paired_intervals(diff)
    for i, cut in enumerate(THRESHOLDS):
        yield dict(
            setting=KEY, archive_year=2021, lead=LEAD,
            threshold_C=int(cut), event_rule="T <= threshold", origins=len(temp),
            first_target=str(stamps.iloc[indices[0]]), last_target=str(stamps.iloc[indices[-1]]),
            events=int(event[:, i].sum()), ties=int((temp[:, 0] == 100 * cut).sum()),
            frequency=event[:, i].mean(), mean_prob_gaussian=gaussian[:, i].mean(),
            mean_prob_mpf=mpf[:, i].mean(), brier_gaussian=loss_g[:, i].mean(),
            brier_mpf=loss_m[:, i].mean(), gaussian_minus_mpf=diff[:, i].mean(),
            lower95=low[i], upper95=high[i], resamples=N_BOOT, block_size=BLOCK,
            bootstrap_seed=BOOT_SEED, weights_sha256=SETTINGS[KEY]["weights_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "data")
    parser.add_argument("--archives", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, default=HERE / "runs" / "jena")
    args = parser.parse_args()
    rows = list(evaluate(args.data, args.archives))
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "thresholds.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(DEVICE, "bf16", bool(DEVICE == "cuda" and SETTINGS[KEY]["mixed_bf16"]
                               and torch.cuda.is_bf16_supported()))
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()

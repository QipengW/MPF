"""Score the frozen Weather checkpoints on the first subsequent Jena archive year.

Download mpi_roof_2020a.zip, mpi_roof_2021a.zip and mpi_roof_2021b.zip from
https://www.bgc-jena.mpg.de/wetter/weather_data.html (MPI-BGC, CC BY 4.0).
The first archive verifies the site, units and column order against weather.csv.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE if (HERE / 'mpf.py').exists() else HERE.parent / 'MPF'
sys.path.insert(0, str(REPO))
from series import Series, SETTINGS, DEVICE, sha
from distribution import seed, features, normal_crps, crps_mix
from evaluate import intervals, nonoverlap
from mpf import load_pretrained

ARCHIVES = {
    "2020a": "6a0be0552a2a26a04c3b41a5281d4a55ae251d4c65ce630971a8662f43b31f9f",
    "2021a": "3785931544fef3e66166e0b3cb1ec4496ee5e92042e7de0d1a094fac64311668",
    "2021b": "772869a7204f2bdf95154334f6314c3cd8a32c3c4df44d95ffa4ab904a5b058c",
}


def read_data(folder, data):
    original = Series("Weather", 96, data)
    ref = pd.read_csv(data / 'weather.csv', parse_dates=['date']).set_index('date')
    parts = []
    for section, expected in ARCHIVES.items():
        path = folder / f'mpi_roof_{section}.zip'
        if sha(path) != expected:
            raise ValueError(f'Archive digest mismatch for {path.name}')
        raw = pd.read_csv(path, encoding='latin1')
        raw.index = pd.to_datetime(raw.pop('Date Time'), format='%d.%m.%Y %H:%M:%S')
        if section == '2020a':
            columns = raw.columns
            assert raw.index.equals(ref.index[:len(raw)])
            assert np.array_equal(ref.values[:len(raw)], raw.values)
        else:
            assert columns.equals(raw.columns)
            parts.append(raw)
    future = pd.concat(parts)
    step = pd.Timedelta(minutes=10)
    assert future.index.equals(pd.date_range(ref.index[-1]+step, '2022-01-01 00:00', freq=step))
    assert future.shape == (52560, 21) and len(ref) == 52696
    assert ref.index[-1] < future.index[0]
    valid = np.isfinite(future.values) & (future.values != -9999)
    x = future.where(valid).ffill().to_numpy(dtype=np.float32)
    assert np.isfinite(x).all()
    z = (torch.as_tensor(x, device=DEVICE) - original.mean) / original.std
    return z, torch.as_tensor(valid, device=DEVICE), len(ref)


@torch.inference_mode()
def score(h, z, valid, offset, out):
    seed()
    key = f'Weather_{h}'
    cfg = SETTINGS[key]
    model = load_pretrained(key)
    past = torch.arange(-96, 0, device=DEVICE)
    leads = torch.arange(h, device=DEVICE)
    origins = torch.arange(96, len(z) - h + 1, device=DEVICE)
    rows = []
    for t in origins.split(cfg['batch']):
        x = z[t[:, None] + past]
        idx = t[:, None] + leads
        y, mask = z[idx], valid[idx]
        mu, sd = model.moments(x, t+offset)
        context = features(x, mu, sd)
        shape = model.head(mu, sd, context)[0]
        const, sym = model.control(context, mu, sd)
        losses = [normal_crps(mu, sd, y), crps_mix(shape, y),
                  crps_mix(const, y), crps_mix(sym, y)]
        sums = [(v * mask).sum((1, 2), dtype=torch.float64) for v in losses]
        rows.append(torch.stack([t + offset, *sums, mask.sum((1, 2))], dim=1))
    per = torch.cat(rows).cpu().numpy()
    assert np.isfinite(per).all() and (per[:, -1] > 0).all()
    assert len(per) == 52560 - 96 - h + 1
    np.save(out / f'crps_sums_{h}.npy', per, allow_pickle=False)
    total = per.sum(axis=0)
    g, m, c, s = total[1:5] / total[-1]
    ci = intervals(key, per, list(SETTINGS).index(key), None)[0]
    return dict(horizon=h, origins=len(per), valid_cells=int(total[-1]),
                gaussian=g, mpf=m, constant=c, symmetric=s, gain_pct=100*(1-m/g),
                lower95_pct=ci[0], upper95_pct=ci[1],
                win_pct=100*np.mean(per[:, 2] < per[:, 1]),
                weights_sha256=cfg['weights_sha256'], **nonoverlap(per, h))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=REPO/'data')
    parser.add_argument('--archives', type=Path, default=HERE)
    parser.add_argument('--out', type=Path, default=HERE/'runs'/'jena')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    seed()
    z, valid, offset = read_data(args.archives, args.data)
    print(f'{DEVICE}, {len(z)} observations, {int((~valid).sum())} missing cells', flush=True)
    rows = []
    for horizon in (96, 192, 336):
        result = score(horizon, z, valid, offset, args.out)
        rows.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
    with (args.out / 'jena_2021.csv').open('w', encoding='utf8', newline='') as file:
        table = csv.DictWriter(file, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    print('Mean CRPS reduction (%)', np.mean([r['gain_pct'] for r in rows]))


if __name__ == '__main__':
    main()

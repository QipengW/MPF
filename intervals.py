"""Estimate validation PIT quantiles and evaluate central 90% intervals for both heads."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

import torch

from series import ROOT, SETTINGS, DEVICE, Series
from mpf import load_pretrained
from distribution import seed

BINS = 65536
NOMINAL = (0.05, 0.95)
FAMILIES = ("gaussian", "mpf")


def mixture_quantile(q, z):
    """Each component quantile brackets the mixture quantile from one side."""
    p, a, b, u, v = z
    t = NormalDist().inv_cdf(q)
    lo, hi = torch.minimum(a + t * u, b + t * v), torch.maximum(a + t * u, b + t * v)
    ru, rv = 1 / (math.sqrt(2) * u), 1 / (math.sqrt(2) * v)
    for _ in range(18):
        x = (lo + hi) * 0.5
        left = p * torch.erf((x - a) * ru) + (1 - p) * torch.erf((x - b) * rv) < 2 * q - 1
        lo, hi = torch.where(left, x, lo), torch.where(left, hi, x)
    return (lo + hi) * 0.5


def quantile(hist, q):
    counts = hist.to(torch.float64).cumsum(0).cpu()
    n = counts[-1].item()
    i = int(torch.searchsorted(counts, n * q))
    prev = counts[i - 1].item() if i else 0
    return (i + (q * n - prev) / (counts[i].item() - prev)) / len(hist)


def batches(key, folder, split):
    cfg = SETTINGS[key]
    data = Series(cfg["dataset"], cfg["horizon"], folder)
    if split == 1:
        data.values[torch.as_tensor(data.visibility == 2, device=DEVICE)] = float("nan")
        data.indices[2] = data.indices[2][:0]
    net = load_pretrained(key)
    for origin in data.indices[split].split(cfg["batch"]):
        x, y, mask = data.batch(origin)
        m, s, z = net(x, origin)
        yield y, mask, m, s, z


@torch.inference_mode()
def fit(key, folder):
    hist = torch.zeros(2, BINS, device=DEVICE, dtype=torch.int64)
    for y, mask, m, s, z in batches(key, folder, 1):
        p, a, b, u, v = z
        vals = [
            torch.special.ndtr((y - m) / s),
            p * torch.special.ndtr((y - a) / u) + (1 - p) * torch.special.ndtr((y - b) / v),
        ]
        for h, x in zip(hist, vals):
            x = x.flatten() if mask is None else x[mask]
            idx = (x * BINS).long().clamp(0, BINS - 1)
            h.scatter_add_(0, idx, torch.ones_like(idx))
    return {name: [quantile(h, q) for q in NOMINAL] for name, h in zip(FAMILIES, hist)}


@torch.inference_mode()
def evaluate(key, folder, levels):
    totals = torch.zeros(4, 4, device=DEVICE, dtype=torch.float64)
    names = ["gaussian", "gaussian_adj", "mpf", "mpf_adj"]
    for y, mask, m, s, z in batches(key, folder, 2):
        for i, name in enumerate(names):
            family = name.split("_")[0]
            q = levels[family] if name.endswith("adj") else NOMINAL
            if family == "gaussian":
                lo, hi = [m + s * NormalDist().inv_cdf(v) for v in q]
            else:
                lo, hi = [mixture_quantile(v, z) for v in q]
            width = hi - lo
            score = width + 20 * ((lo - y).relu() + (y - hi).relu())
            for j, x in enumerate(((lo <= y) & (y <= hi), width, score)):
                totals[i, j] += (x if mask is None else x * mask).sum(dtype=torch.float64)
            totals[i, 3] += y.numel() if mask is None else mask.sum()
    assert torch.isfinite(totals).all() and (totals[:, 3] > 0).all()
    rows = []
    for name, (cover, width, score, n) in zip(names, totals.tolist()):
        q = levels[name.split("_")[0]] if name.endswith("adj") else NOMINAL
        rows.append(
            dict(
                setting=key,
                method=name,
                targets=int(n),
                low=q[0],
                high=q[1],
                coverage=cover / n,
                abs_error_pp=100 * abs(cover / n - 0.9),
                width=width / n,
                interval_score=score / n,
            )
        )
    return rows


def run(keys, folder_for, out):
    seed()
    out.mkdir(exist_ok=True, parents=True)
    lv = {}
    for key in keys:
        lv[key] = fit(key, folder_for(key))
        print("validation", key, lv[key], flush=True)
    (out / "pit_levels.json").write_text(json.dumps(lv, indent=2) + "\n", encoding="utf8")
    with (out / "intervals.csv").open("w", newline="", encoding="utf8") as f:
        for key in keys:
            rows = evaluate(key, folder_for(key), lv[key])
            if key == keys[0]:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print("test", key, [round(r["coverage"], 5) for r in rows], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("setting", choices=[*SETTINGS, "all"])
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--out", type=Path, default=ROOT / "runs" / "intervals")
    args = cli.parse_args()
    run(list(SETTINGS) if args.setting == "all" else [args.setting], lambda _: args.data, args.out)

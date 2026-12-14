"""Recompute point, distribution and interval scores on the fixed test folds."""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import torch
from series import Series, SETTINGS, ROOT
from mpf import load_pretrained
from distribution import normal_crps, features, crps_mix, quantile, seed


def nonoverlap(per, horizon):
    """One origin every 96+h steps from the first eligible origin of each run."""
    idx = per[:, 0].astype(np.int64)
    first = np.maximum.accumulate(np.where(np.r_[True, np.diff(idx) > 1], idx, -1))
    use = per[(idx-first) % (96+horizon) == 0]
    assert len(use) and (np.diff(use[:, 0]) >= 96+horizon).all()
    return dict(disjoint_count=len(use),
                disjoint_gain_pct=float(100*(1-use[:, 2].sum()/use[:, 1].sum())))


def intervals(key, arr, seq, series):
    rng = np.random.default_rng(4042 + seq)
    x = arr[:, [1, 2, 3, 4]]
    n, h = len(x), int(key.split("_")[1])
    if key.startswith("ECG"):
        ids, edges = series.segments
        unit = np.repeat(ids, np.diff(edges))[arr[:, 0].astype(int)]
        blocks = np.array([x[unit == i].sum(0) for i in np.unique(unit)])
        nsub = len(blocks)
        draws = rng.integers(nsub, size=(10000, nsub))
        sums = blocks[draws].sum(1)
    else:
        assert np.all(np.diff(arr[:, 0]) == 1)
        block = 2 * (96 + h)
        a = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(np.r_[x, x[:block]], axis=0)])
        starts = rng.integers(n, size=(10000, math.ceil(n / block)))
        lengths = np.full(starts.shape[1], block)
        lengths[-1] = n - block * (len(lengths) - 1)
        sums = (a[starts + lengths] - a[starts]).sum(1)
    return np.percentile(100 * (1 - sums[:, 1:] / sums[:, 0, None]), [2.5, 97.5], axis=0).T


@torch.inference_mode()
def evaluate(setting, folder=ROOT / "data", weights=None, batch=None, bootstrap=False):
    seed()
    cfg = SETTINGS[setting]
    data = Series(cfg["dataset"], cfg["horizon"], folder)
    model = load_pretrained(setting, weights)
    counts = []
    z = 1.6448536269514722
    for origin in data.indices[2].split(batch or cfg["batch"]):
        x, y, mask = data.batch(origin)
        mu, sd = model.moments(x, origin)
        context = features(x, mu, sd)
        shape, w, both = model.head(mu, sd, context)
        constant, symmetric = model.control(context, mu, sd)
        lo, hi = quantile(0.05, shape), quantile(0.95, shape)
        err = (mu - y).abs()
        scores = dict(
            gaussian=normal_crps(mu, sd, y),
            mpf=crps_mix(shape, y),
            scale=normal_crps(mu, w, y),
            scale_shape=crps_mix(both, y),
            mse=err.square(),
            mae=err,
            constant=crps_mix(constant, y),
            symmetric=crps_mix(symmetric, y),
            coverage90_gaussian=err <= z * sd,
            coverage90_mpf=(lo <= y) & (y <= hi),
            width90_gaussian=2 * z * sd,
            width90_mpf=hi - lo,
        )
        sums = [
            (v if mask is None else v * mask).sum((1, 2), dtype=torch.float64)
            for v in scores.values()
        ]
        num = (
            mask.sum((1, 2), dtype=torch.float64)
            if mask is not None
            else torch.full_like(sums[0], y[0].numel())
        )
        counts.append(torch.stack([origin, *sums, num], 1).cpu().numpy())
    per = np.concatenate(counts)
    total = per[:, 1:].sum(0)
    if not np.isfinite(total).all() or total[-1] == 0:
        raise ValueError("Invalid test totals")
    row = dict(zip(scores, (total[:-1] / total[-1]).tolist()))
    row.update(targets=int(total[-1]), relative_gain_pct=100 * (1 - row["mpf"] / row["gaussian"]))
    row["origin_win_rate"] = float((per[:, 2] < per[:, 1]).mean())
    row.update(nonoverlap(per, cfg["horizon"]))
    row["refitted_gain_pct"] = 100 * (1-row["scale_shape"]/row["scale"])
    if bootstrap:
        ci = intervals(setting, per, list(SETTINGS).index(setting), data)
        row.update(lower95_pct=float(ci[0, 0]), upper95_pct=float(ci[0, 1]))
        sc = intervals(setting, per[:, [0,3,4,1,2]], list(SETTINGS).index(setting), data)[0]
        row.update(refitted_low=float(sc[0]), refitted_high=float(sc[1]))
    return row


def reference():
    with (ROOT / "results" / "benchmark.csv").open(encoding="utf8", newline="") as stream:
        return {r["setting"]: r for r in csv.DictReader(stream)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=[*SETTINGS, "all"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--weights", type=Path, help="Explicitly supplied model for one setting")
    parser.add_argument("--batch", type=int, help="Override the archived evaluation batch size")
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()
    if args.setting == "all" and args.weights:
        parser.error("Choose one setting when using --weights")
    ref = reference()
    for key in SETTINGS if args.setting == "all" else [args.setting]:
        result = evaluate(key, args.data, args.weights, args.batch, args.bootstrap)
        result["delta_to_reference"] = result["mpf"] - float(ref[key]["mpf"])
        print(json.dumps({"setting": key, **result}, allow_nan=False), flush=True)

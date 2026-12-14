"""Time-indexed folds. Earlier observations may be used as context for later targets."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
L = 96
SETTINGS = json.loads((ROOT / "settings.json").read_text(encoding="utf8"))
FILES = {
    "Traffic": (
        "traffic.csv",
        "cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16",
        168,
    ),
    "Electricity": (
        "electricity.csv",
        "7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad",
        24,
    ),
    "Weather": (
        "weather.csv",
        "34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63",
        144,
    ),
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def load_csv(name, folder):
    import pandas as pd

    filename, pinned, period = FILES[name]
    path = folder / filename
    if sha(path) != pinned:
        raise ValueError(f"{filename} does not match the benchmark release. See README.")
    frame = pd.read_csv(path)
    stamp = pd.to_datetime(frame.pop("date"))
    if not stamp.is_monotonic_increasing:
        raise ValueError("Unsorted timestamps")
    if "OT" in frame and frame.columns[-1] != "OT":
        frame["OT"] = frame.pop("OT")
    x = np.ascontiguousarray(frame.to_numpy(dtype=np.float32))
    mask = None
    if name == "Weather":
        mask = x != -9999
        previous = np.maximum.accumulate(np.where(mask, np.arange(len(x))[:, None], -1), axis=0)
        x = np.take_along_axis(x, previous.clip(0), axis=0)
        x[previous < 0] = 0
    return x, mask, pinned, period


class Series:
    def __init__(self, name, horizon, folder=ROOT / "data"):
        folder = Path(folder)
        if name in FILES:
            x, valid, source, period = load_csv(name, folder)
            edges = np.array([0, len(x)], dtype=np.int64)
            ids = ["series"]
        else:
            path = folder / f"{name}.npz"
            if not path.exists():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as data:
                x = data["values"].astype(np.float32, copy=False)
                edges = (
                    data["offsets"] if "offsets" in data else np.array([0, len(x)], dtype=np.int64)
                )
                ids = data["subjects"] if "subjects" in data else ["series"]
                valid = data["valid"].astype(bool, copy=False) if "valid" in data else None
            source = sha(path)
            period = 365 if name == "Geoscience" else 60
        assert x.ndim == 2 and np.isfinite(x).all() and len(edges) == len(ids) + 1
        assert edges[0] == 0 and edges[-1] == len(x) and (np.diff(edges) > 0).all()
        self.name, self.horizon, self.channels, self.period = name, horizon, x.shape[1], period
        self.visibility = np.zeros(len(x), dtype=np.int8)
        self.fold_lengths = [0, 0, 0]
        origins = [[], [], []]
        for subject in dict.fromkeys(ids):
            selected = np.flatnonzero(np.asarray(ids) == subject)
            total = int(np.diff(edges)[selected].sum())
            marks = (0, 3 * total // 5, 4 * total // 5, total)
            cursor = 0
            for i in selected:
                start, end = map(int, edges[i : i + 2])
                for group in range(3):
                    begin = start + max(0, marks[group] - cursor)
                    stop = start + min(end - start, marks[group + 1] - cursor)
                    if stop <= begin:
                        continue
                    self.visibility[begin:stop] = group
                    self.fold_lengths[group] += stop - begin
                    # All input and target points must come from one raw recording.
                    first = max(start + L, begin)
                    if first + horizon <= stop:
                        origins[group].append(np.arange(first, stop - horizon + 1, dtype=np.int64))
                cursor += end - start
        if not all(origins):
            raise ValueError(
                f"{name} H{horizon} has no complete timestamp windows on at least one split"
            )
        self.indices = [torch.as_tensor(np.concatenate(v), device=DEVICE) for v in origins]
        assert sum(self.fold_lengths) == len(x)
        values = torch.as_tensor(x, device=DEVICE)
        mask = torch.as_tensor(self.visibility == 0, device=DEVICE)
        available = torch.as_tensor(valid, device=DEVICE) if valid is not None else None
        a = values[mask]
        if available is None:
            mean, std = a.mean(0), a.std(0, unbiased=False)
        else:
            chosen = available[mask]
            count = chosen.sum(0).clamp_min(1)
            mean = (a * chosen).sum(0) / count
            std = ((a - mean).square() * chosen).sum(0).div(count).sqrt()
        self.mean = mean
        self.std = std.clamp_min(1e-6)
        self.values = ((values - mean) / std.clamp_min(1e-6)).contiguous()
        self.valid = available
        self.segments = (np.asarray(ids), edges)
        c = SETTINGS[f"{name}_{horizon}"]
        if (
            c["features"] != self.channels
            or c["fold_lengths"] != self.fold_lengths
            or c["origins"] != [len(i) for i in self.indices]
        ):
            raise ValueError("Prepared data do not match the reference splits")
        self.past = torch.arange(-L, 0, device=DEVICE)
        self.future = torch.arange(horizon, device=DEVICE)
        self.identity = dict(
            source_sha256=source,
            shape=list(x.shape),
            segments=len(ids),
            subjects=len(set(ids)),
            fold_timesteps=self.fold_lengths,
            origins=[len(i) for i in self.indices],
            lookback=L,
            horizon=horizon,
            data=name,
            period=period,
        )

    def batch(self, origin):
        x = self.values[origin[:, None] + self.past]
        target = origin[:, None] + self.future
        return x, self.values[target], None if self.valid is None else self.valid[target]


def amp(enabled):
    return torch.autocast(
        device_type=DEVICE,
        dtype=torch.bfloat16,
        enabled=bool(enabled) and DEVICE == "cuda" and torch.cuda.is_bf16_supported(),
    )

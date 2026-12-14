"""Forecast locations and scales. All lookbacks are 96 ticks."""
import math
import numpy as np
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from series import DEVICE, L
from local import Forecaster, correlated_channels, seasonal_profile
from mixers import Multivariate


def weekly(data):
    n = data.fold_lengths[0] // 168
    w = data.values[: n * 168].reshape(n, 168, -1).sort(0).values
    p = w[n // 10 : n - n // 10].mean(0)
    return p


def standardize(x):
    v, m = torch.var_mean(x, dim=-1, keepdim=True, unbiased=False)
    s = (v + 0.001).sqrt()
    return (x - m) / s, m, s


class PhaseResponse(nn.Module):
    def __init__(self, data, arm):
        super().__init__()
        self.arm = arm
        width = 128 if arm in ("calendar", "shared", "direct") else 192
        self.h = data.horizon
        self.register_buffer("profile", weekly(data))
        self.register_buffer("past", data.past)
        self.register_buffer("future", data.future)
        self.register_buffer("phase", torch.eye(168, device=data.values.device))
        self.cal = nn.Linear(168, 32, bias=False)
        self.enc = nn.Linear(96, width)
        self.penc = nn.Linear(96, width, bias=False)
        self.season = nn.Linear(32, width, bias=False)
        self.pool = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, width))
        self.fuse = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.10),
        )
        self.out = nn.Linear(width, self.h)
        self.sigma = nn.Linear(width, self.h)
        self.skip = nn.Linear(96, self.h)
        self.correction = nn.Linear(width, 1)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)
        nn.init.constant_(self.sigma.bias, -1.05)

    def forward(self, x, origin):
        z, m, s = standardize(x.transpose(1, 2).contiguous())
        v = self.enc(z)
        if self.arm not in ("direct",):
            v = v + self.season(self.cal(self.phase[origin % 168]))[:, None, :]
        if self.arm in ("profile", "response", "contrast", "align"):
            p = self.profile[(origin[:, None] + self.past) % 168].transpose(1, 2)
            q = self.profile[(origin[:, None] + self.future) % 168].transpose(1, 2)
            a, b, c = standardize(p)
            q = ((q - b) / c).clamp(-6.0, 8.0)
            v = v + self.penc(a)
        if self.arm in ("shared", "contrast", "align"):
            v = v + self.pool(v.mean(dim=1, keepdim=True))
        u = self.fuse(v)
        shift = self.skip(z).float() + self.out(u).float()
        if self.arm in ("profile", "contrast", "response", "align"):
            w = self.correction(u).float().sigmoid()
            if self.arm in ("response", "align"):
                cov = (z * a).mean(-1, keepdim=True)
                w = w * cov.clamp(0, 1)
            shift = shift + w * q
        mu = m + s * shift
        scale = 0.012 + s * F.softplus(self.sigma(u).float())
        return mu.transpose(1, 2), scale.transpose(1, 2), s.transpose(1, 2)


def climatology(data, trend, order):
    # Continuous phase prevents the annual reference from drifting across leap years.
    n = data.fold_lengths[0]
    t = np.arange(len(data.values))
    phase = 2 * np.pi * t[:, None] / 365.2425 * np.arange(1, order + 1)
    seasonal = np.c_[np.ones(len(t)), np.sin(phase), np.cos(phase)]
    design = np.c_[seasonal, t / n - 0.5]
    x = data.values[:n].cpu().numpy().astype("float64")
    coeff = np.linalg.lstsq(design[:n], x, rcond=None)[0]
    # Only the atmospheric variables have a secular component in the trend arm.
    coeff[-1] *= np.array([0, trend, trend, 0])
    reference = design @ coeff
    spread = np.maximum(
        0.06, seasonal @ np.linalg.lstsq(seasonal[:n], np.abs(x - reference[:n]), rcond=None)[0]
    )
    return [
        torch.as_tensor(a, dtype=torch.float32, device=data.values.device)
        for a in (reference, spread)
    ]


class SeasonResponse(nn.Module):
    def __init__(self, data, arm):
        super().__init__()
        trend = dict(annual=0.0, secular=0.75, adapt=0.4, local=1.0, river=0.65)[arm]
        ref, scale = climatology(data, trend, 3 if arm != "local" else 6)
        self.register_buffer("ref", ref)
        self.register_buffer("spread", scale)
        self.register_buffer("past", data.past)
        self.register_buffer("future", data.future)
        self.register_buffer(
            "basis",
            torch.exp(
                -(data.future[:, None].float())
                / torch.tensor([1.0, 3.0, 8.0, 20.0, 48.0, 120.0, 500.0], device=ref.device)
            ),
        )
        self.register_buffer("lags", torch.tensor([1.0, 3.0, 10.0, 32.0, 96.0], device=ref.device))
        self.register_buffer(
            "kernel", F.softmax((data.past.float() + 1)[:, None] / self.lags, dim=0)
        )
        self.register_buffer(
            "decay",
            torch.exp(
                -(data.future[:, None].float() + 1)
                / torch.tensor([0.8, 1.4, 2.9, 21.0], device=ref.device)
            ),
        )
        self.encoder = nn.Sequential(
            nn.Linear(32, 48), nn.SiLU(), nn.Dropout(0.3), nn.Linear(48, 56)
        )
        self.static = nn.Linear(32, 56, bias=False)
        self.arm = arm
        nn.init.zeros_(self.static.weight)
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)

    def forward(self, x, origin):
        idx = origin[:, None] + self.future
        a = x - self.ref[origin[:, None] + self.past]
        now = a[:, -1, :]
        features = torch.cat(
            [
                (a.transpose(1, 2) @ self.kernel).float().flatten(1),
                now,
                now - a[:, -2, :],
                self.ref[origin],
            ],
            dim=1,
        )
        params = self.static(features)
        if self.arm not in ("annual", "secular"):
            params = params + self.encoder(features)
        # Shared lead basis limits the effective degrees of freedom at long horizons.
        correction = (self.basis @ params.reshape(-1, 7, 8)).float()
        shift, logs = correction.chunk(2, dim=2)
        mu = self.ref[idx] + self.decay * now[:, None] + shift
        sigma = 0.018 + self.spread[idx] * F.softplus(1.0 + logs)
        return mu, sigma, None


class RobustResponse(SeasonResponse):
    def __init__(self, data, arm):
        super().__init__(data, "river")
        self.loss_arm = arm
        # Rainfall and river flow are positively skewed. A learned constant offset allows
        # asymmetry in the point loss without changing the location/scale interface.
        self.constant = nn.Parameter(torch.zeros(1, 1, 4))

    def forward(self, x, o):
        location, scale, _ = super().forward(x, o)
        return location + self.constant, scale, None


def build_local(data, args, profile, before=None):
    neighbors = correlated_channels(data, getattr(args, "neighbors", 0), profile, before)
    return Forecaster(
        L,
        data.horizon,
        data.channels,
        profile,
        args.width,
        args.groups,
        args.resolution,
        args.dropout,
        args.season,
        getattr(args, "spectral", 0),
        neighbors,
    ).to(DEVICE)


class SmoothProjection(nn.Module):
    def __init__(self, dense):
        super().__init__()
        self.horizon = dense.out_features
        knots = 1 + math.ceil((self.horizon - 1) / 12)
        indices = (
            torch.linspace(0, self.horizon - 1, knots, device=dense.weight.device).round().long()
        )
        self.projection = nn.Linear(
            dense.in_features, knots, bias=dense.bias is not None, device=dense.weight.device
        )
        with torch.no_grad():
            self.projection.weight.copy_(dense.weight.index_select(0, indices))
            if dense.bias is not None:
                self.projection.bias.copy_(dense.bias.index_select(0, indices))

    def forward(self, inputs):
        return F.interpolate(
            self.projection(inputs), size=self.horizon, mode="linear", align_corners=True
        )


class HistoryMoments(nn.Module):
    def __init__(self, local, data, width, encoder):
        super().__init__()
        self.local = local
        self.multivariate = Multivariate(encoder, data)
        self.horizon = data.horizon
        self.phase = nn.Embedding(data.period, 8)
        self.variable = nn.Parameter(torch.zeros(data.channels, 8))
        self.context = nn.Linear(width, 8)
        knots = max(2, math.ceil(data.horizon / 12))
        self.moments = nn.Linear(8, 2 * knots)
        nn.init.normal_(self.phase.weight, std=0.1)
        nn.init.zeros_(self.moments.weight)
        nn.init.zeros_(self.moments.bias)

    def distribution(self, history, origins):
        (local_mean, local_scale), state = self.local._forecast(history, origins)
        global_mean = self.multivariate(history, origins).float()
        phase = self.phase(origins.remainder(self.phase.num_embeddings))[:, None]
        context = (self.context(state) + self.variable + phase).tanh()
        logits, log_spread = self.moments(context).float().chunk(2, dim=-1)
        weights, log_spread = [
            F.interpolate(x, size=self.horizon, mode="linear", align_corners=True).transpose(1, 2)
            for x in (logits, log_spread)
        ]
        weights = (weights + 1).sigmoid()
        offset = global_mean - local_mean
        location = local_mean + weights * offset
        # Total variance includes disagreement between the two conditional locations.
        ratio = (2 * log_spread.tanh()).exp()
        variance = local_scale.square() * (1 + weights * (ratio - 1))
        variance = variance + weights * (1 - weights) * offset.square()
        return (location, variance.clamp_min(1e-8).sqrt()), state

    def forward(self, history, origins):
        return self.distribution(history, origins)[0]

    def with_reliability(self, history, origins):
        distribution, state = self.distribution(history, origins)
        return distribution, self.local.reliability(state).float().transpose(1, 2).sigmoid()


def build(data, config, before=None):
    """If before is set, construct the local teacher on the eligible training period."""
    arm = config["branch"]
    if arm in ("robust", "balanced"):
        return RobustResponse(data, arm).to(DEVICE)
    if arm in ("contrast", "align"):
        return PhaseResponse(data, arm).to(DEVICE)
    args = SimpleNamespace(**config["network"])
    profile = seasonal_profile(data, before=before) if args.season != "off" else None
    local = build_local(data, args, profile, before)
    if before is not None:
        return local
    if getattr(args, "history_variant", None) == "smooth":
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if DEVICE == "cuda" else []
        ):
            for name in ("trend", "location", "log_scale", "spectral_skip"):
                dense = getattr(local, name)
                if dense is not None:
                    setattr(local, name, SmoothProjection(dense))
            local.coarse = None
    if getattr(args, "encoder", None):
        return HistoryMoments(local, data, args.width, args.encoder).to(DEVICE)
    return local

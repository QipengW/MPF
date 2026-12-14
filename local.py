"""Direct Gaussian marginal forecasting from observed multivariate history."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def seasonal_profile(data, before=None):
    period = {"Traffic": 168, "Electricity": 168, "Weather": 144, "Geoscience": 365}.get(data.name)
    if period is None:
        return None
    device = data.values.device
    indices = torch.as_tensor(data.visibility == 0, device=device).nonzero().flatten()
    if before is not None:
        indices = indices[indices < before]
    phases = indices.remainder(period)
    values = data.values[indices]
    valid = torch.ones_like(values) if data.valid is None else data.valid[indices].to(values.dtype)
    sums = values.new_zeros(period, data.channels).index_add_(0, phases, values * valid)
    counts = values.new_zeros(period, data.channels).index_add_(0, phases, valid)
    return sums / counts.clamp_min(1)


def correlated_channels(data, count, profile=None, before=None):
    if not count or data.channels < 2:
        return None
    indices = torch.as_tensor(data.visibility == 0, device=data.values.device).nonzero().flatten()
    if before is not None:
        indices = indices[indices < before]
    values = data.values[indices]
    if profile is not None:
        values = values - profile[indices.remainder(len(profile))]
    values = F.normalize(values - values.mean(dim=0), dim=0)
    corr = values.T @ values
    corr.fill_diagonal_(0)
    scores, indices = corr.abs().topk(min(count, data.channels - 1), dim=1)
    weights = scores.softmax(dim=1) * corr.gather(1, indices).sign()
    return indices, weights


class Forecaster(nn.Module):
    def __init__(
        self,
        history,
        horizon,
        channels,
        profile,
        width=64,
        groups=4,
        resolution=12,
        dropout=0.05,
        season="learned",
        spectral=0,
        neighbors=None,
    ):
        super().__init__()
        self.horizon = horizon
        self.profile = (
            None
            if profile is None or season == "off"
            else nn.Parameter(profile.clone(), requires_grad=season == "learned")
        )
        self.register_buffer("past", torch.arange(-history, 0), persistent=False)
        self.register_buffer("future", torch.arange(horizon), persistent=False)
        self.encode = nn.Sequential(nn.Linear(history + 3, width), nn.LayerNorm(width), nn.GELU())
        self.trend = nn.Linear(history, horizon, bias=False)
        nn.init.zeros_(self.trend.weight)
        self.spectral_bins = spectral
        self.spectral_context = nn.Linear(2 * spectral, width) if spectral else None
        self.spectral_skip = nn.Linear(2 * spectral, horizon, bias=False) if spectral else None
        if self.spectral_skip is not None:
            nn.init.zeros_(self.spectral_skip.weight)
        if neighbors is not None:
            self.register_buffer("neighbor_ids", neighbors[0], persistent=False)
            self.register_buffer("neighbor_weights", neighbors[1], persistent=False)
        else:
            self.neighbor_ids = None
        self.spatial = nn.Linear(width, width, bias=False) if neighbors is not None else None
        if groups:
            groups = min(groups, channels)
            if groups == channels:
                self.channel_weights = nn.Parameter(torch.eye(channels) * 4)
            else:
                self.channel_weights = nn.Parameter(torch.randn(channels, groups) * 0.1)
            self.cross = nn.Linear(width, width, bias=False)
        else:
            self.register_parameter("channel_weights", None)
        self.features = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout)
        )
        self.location = nn.Linear(width, horizon)
        self.log_scale = nn.Linear(width, horizon)
        self.reliability = nn.Linear(width, horizon)
        knots = max(2, math.ceil((horizon - 1) / resolution) + 1) if resolution else 0
        self.coarse = nn.Linear(width, 2 * knots) if knots else None
        for head in (self.location, self.log_scale, self.coarse):
            if head is not None:
                nn.init.normal_(head.weight, std=0.015)
                nn.init.zeros_(head.bias)

    def _forecast(self, history, origins):
        if self.profile is None:
            residual, baseline = history, 0
        else:
            period = self.profile.shape[0]
            residual = history - self.profile[(origins[:, None] + self.past).remainder(period)]
            baseline = self.profile[(origins[:, None] + self.future).remainder(period)]
        center = residual.mean(dim=1, keepdim=True)
        spread = (residual - center).square().mean(dim=1, keepdim=True).add(0.01).sqrt()
        normalized = ((residual - center) / spread).transpose(1, 2)
        recent = normalized[..., -12:].mean(dim=-1, keepdim=True)
        stats = torch.cat((center.transpose(1, 2), spread.transpose(1, 2).log(), recent), dim=-1)
        hidden = self.encode(torch.cat((normalized, stats), dim=-1))
        if self.spectral_context is not None:
            spectrum = torch.fft.rfft(normalized.float(), norm="forward")[
                ..., 1 : self.spectral_bins + 1
            ]
            spectrum = torch.cat((spectrum.real, spectrum.imag), dim=-1)
            hidden = hidden + self.spectral_context(spectrum)
        if self.channel_weights is not None:
            pool = self.channel_weights.softmax(dim=0).T @ hidden
            hidden = hidden + self.cross(self.channel_weights.softmax(dim=1) @ pool)
        if self.spatial is not None:
            nearby = (hidden[:, self.neighbor_ids] * self.neighbor_weights[None, :, :, None]).sum(
                dim=2
            )
            hidden = hidden + self.spatial(nearby)
        hidden = hidden + self.features(hidden)
        delta = self.trend(normalized) + self.location(hidden)
        if self.spectral_skip is not None:
            delta = delta + self.spectral_skip(spectrum)
        log_scale = self.log_scale(hidden)
        if self.coarse is not None:
            coarse_loc, coarse_scale = self.coarse(hidden).chunk(2, dim=-1)
            delta = delta + F.interpolate(
                coarse_loc, size=self.horizon, mode="linear", align_corners=True
            )
            log_scale = log_scale + F.interpolate(
                coarse_scale, size=self.horizon, mode="linear", align_corners=True
            )
        location = baseline + center + spread * delta.transpose(1, 2).float()
        scale = 0.02 + spread * F.softplus(log_scale.transpose(1, 2).float())
        return (location, scale), hidden

    def forward(self, history, origins):
        return self._forecast(history, origins)[0]

    def with_reliability(self, history, origins):
        prediction, hidden = self._forecast(history, origins)
        gate = self.reliability(hidden).transpose(1, 2).float().sigmoid()
        return prediction, gate


def normal_crps(location, scale, target):
    z = (target - location) / scale
    return scale * (
        z * torch.erf(z / math.sqrt(2))
        + math.sqrt(2 / math.pi) * torch.exp(-0.5 * z.square())
        - 1 / math.sqrt(math.pi)
    )

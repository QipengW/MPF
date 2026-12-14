"""Moment-preserving density layer, closed-form CRPS and prediction intervals."""
import math
import random
import numpy as np
import torch
from torch import nn
from local import normal_crps
from teacher import _expected_absolute as folded

SEED, STEPS, BATCH, LIMIT = 42, 600, 4096, 1048576
MODES = ["base", "shape", "scale", "scale_shape"]


def seed():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")


class Head(nn.Module):
    """Six inputs, one 16-unit hidden layer and one or three outputs."""

    def __init__(self, shape):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 3 if shape else 1))
        nn.init.zeros_(self.fc[-1].weight)
        with torch.no_grad():
            self.fc[-1].bias.copy_(torch.tensor([1.45, 0.0, 0.32] if shape else [0.0]))

    def forward(self, features):
        return self.fc(features)


def scale_factor(z):
    return (0.85 * z[..., 0].tanh()).exp()


def components(mu, s, z):
    a, b, c = z.unbind(-1)
    p = 0.02 + 0.96 * a.sigmoid()
    gap = 5 * b.tanh()
    ratio = (2 * c.tanh()).exp()
    width = s * torch.rsqrt(p + (1 - p) * ratio.square() + p * (1 - p) * gap.square())
    return p, mu - (1 - p) * gap * width, mu + p * gap * width, width, ratio * width


def crps_mix(params, y):
    p, l, r, u, v = params
    t = 1 - p
    return (
        p * folded(l - y, u)
        + t * folded(r - y, v)
        - (p.square() * u + t.square() * v) / math.sqrt(math.pi)
        - p * t * folded(l - r, (u.square() + v.square()).sqrt())
    )


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.width = Head(False)
        self.shape = Head(True)
        self.both = Head(True)

    def forward(self, mu, s, x):
        w = s * scale_factor(self.width(x))
        return components(mu, s, self.shape(x)), w, components(mu, w, self.both(x))


def analytic_checks():
    g = torch.Generator().manual_seed(537)
    m, y, s = torch.randn(3, 4000, generator=g, dtype=torch.float64)
    s = s.exp()
    z = torch.randn(4000, 3, generator=g, dtype=torch.float64)
    p, l, r, u, v = components(m, s, z)
    err1 = (p * l + (1 - p) * r - m).abs().max().item()
    vtot = p * (u.square() + (l - m).square()) + (1 - p) * (v.square() + (r - m).square())
    err2 = (vtot / s.square() - 1).abs().max().item()
    same = crps_mix(components(m, s, 0 * z), y)
    err3 = (same - normal_crps(m, s, y)).abs().max().item()
    assert max(err1, err2, err3) < 1e-10
    grid = torch.linspace(-24.0, 24.0, 30001, dtype=m.dtype)
    exact = crps_mix((p, l, r, u, v), y)
    for j in [2, 6, 8, 20]:
        cdf = p[j] * torch.special.ndtr((grid - l[j]) / u[j]) + (1 - p[j]) * torch.special.ndtr(
            (grid - r[j]) / v[j]
        )
        loss = (cdf - (grid >= y[j]).double()).square()
        assert abs(torch.trapz(loss, grid) - exact[j]) < 0.001
    return [err1, err2, err3]


def features(x, m, s):
    eps = 0.01

    def spread(z):
        return (z.var(1, unbiased=False, keepdim=True) + eps).sqrt()

    norm = spread(x)
    horizon = (
        torch.arange(1, m.shape[1] + 1, device=m.device, dtype=m.dtype)[None, :, None] / m.shape[1]
    )
    return torch.stack(
        [
            m.asinh(),
            s.log(),
            ((x[:, -1:] - m) / s).asinh(),
            norm.log().expand_as(m),
            (spread(x[:, -12:]) / norm).log().expand_as(m),
            horizon.expand_as(m),
        ],
        -1,
    )


class Controls(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = Head(True)
        self.const = nn.Parameter(torch.tensor([1.45, 0.0, 0.32]))

    def forward(self, x, mu, s):
        z = self.model(x)
        zero_gap = torch.stack([z[..., 0], torch.zeros_like(mu), z[..., 2]], -1)
        return (components(mu, s, self.const.expand_as(z)), components(mu, s, zero_gap))


@torch.no_grad()
def quantile(q, z, depth=18):
    if q not in (0.05, 0.95):
        raise ValueError("Use 0.05 or 0.95 for a central 90% interval")
    p, l, r, u, v = z
    # At either endpoint, both CDFs are on the same side of the target level.
    t = 1.6448536269514722 * (1 if q > 0.5 else -1)
    lo = torch.minimum(l + t * u, r + t * v)
    hi = torch.maximum(l + t * u, r + t * v)
    iu = 1 / (math.sqrt(2) * u)
    iv = 1 / (math.sqrt(2) * v)
    for j in range(depth):
        m = (lo + hi) * 0.5
        low = p * torch.erf((m - l) * iu) + (1 - p) * torch.erf((m - r) * iv) < 2 * q - 1
        lo, hi = torch.where(low, m, lo), torch.where(low, hi, m)
    return (lo + hi) * 0.5

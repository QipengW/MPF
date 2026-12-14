"""Fit the conditional mixture and its four controls on validation outcomes only."""
import torch
import numpy as np
from series import DEVICE as DEV
from distribution import (
    SEED,
    STEPS,
    BATCH,
    LIMIT,
    Readout,
    Controls,
    Head,
    components,
    scale_factor,
    normal_crps,
    crps_mix,
    features,
    seed,
)


@torch.no_grad()
def validation_batches(model, data, batch):
    for origins in data.indices[1].split(batch):
        hist, target, mask = data.batch(origins)
        m, s = model.moments(hist, origins)
        yield features(hist, m, s), m, s, target, mask, origins


@torch.no_grad()
def sample(model, data, batch):
    total = len(data.indices[1]) * data.horizon * data.channels
    size = min(total, LIMIT)
    rng = np.random.default_rng(SEED)
    ix = ((np.arange(size) + rng.random(size)) * (total / size)).astype(np.int64)
    rows = []
    pos = 0
    for x, m, s, y, v, _ in validation_batches(model, data, batch):
        end = pos + m.numel()
        i = torch.as_tensor(
            ix[np.searchsorted(ix, pos) : np.searchsorted(ix, end)] - pos, device=DEV
        )
        pos = end
        if v is not None:
            i = i[v.flatten()[i].bool()]
        rows.append(
            torch.cat(
                [
                    x.reshape(-1, 6)[i],
                    m.reshape(-1, 1)[i],
                    s.reshape(-1, 1)[i],
                    y.reshape(-1, 1)[i],
                ],
                1,
            )
        )
    table = torch.cat(rows)
    assert (
        pos == total and len(table) > 0 and torch.isfinite(table).all() and (table[:, 7] > 0).all()
    )
    return table


def train_head(table):
    seed()
    model = Readout().to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=0.003)
    g = torch.Generator(device=DEV).manual_seed(SEED)
    for z in range(STEPS):
        batch = table[torch.randint(len(table), (BATCH,), device=DEV, generator=g)]
        x = batch[:, :6]
        m, s, y = batch[:, 6:].unbind(-1)
        w = s * scale_factor(model.width(x))
        shape = components(m, s, model.shape(x))
        # Width is optimized separately; the second shape module sees its frozen current value.
        both = components(m, w.detach(), model.both(x))
        loss = (normal_crps(m, w, y) + crps_mix(shape, y) + crps_mix(both, y)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def fit_arms(table):
    seed()
    _ = Head(False)
    model = Controls().to(DEV)
    optim = torch.optim.Adam(model.parameters(), lr=0.003)
    gen = torch.Generator(device=DEV).manual_seed(SEED)
    for i in range(STEPS):
        batch = table[torch.randint(len(table), (BATCH,), device=DEV, generator=gen)]
        x = batch[:, :6]
        m, s, y = batch[:, 6:].unbind(-1)
        a, b = model(x, m, s)
        loss = (crps_mix(a, y) + crps_mix(b, y)).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
    return model.eval()


def fit_output(model, data, batch):
    model.eval().requires_grad_(False)
    table = sample(model, data, batch)
    model.head = train_head(table)
    model.control = fit_arms(table)
    return model.eval().requires_grad_(False)

"""Fit one prespecified MPF model. Use evaluate.py in a separate command for testing."""
import argparse
import copy
from pathlib import Path
import math
import torch
from series import SETTINGS, ROOT, DEVICE, Series, L, amp
from mpf import MPF, save_weights
from distribution import seed, normal_crps
from calibration import fit_output
from backbones import build
from teacher import teacher_pass, reliability_target, distill_loss


def masked(x, valid):
    if valid is None:
        return x.mean()
    return (x * valid).sum() / valid.sum().clamp_min(1)


def trainable_folds(data, cfg):
    """Split the early training segment with a gap between teacher and student windows."""
    ordered = data.indices[0].sort().values
    cutoff = ordered[3 * len(ordered) // 4]
    early = ordered[ordered + cfg["horizon"] <= cutoff]
    boundary = early[7 * len(early) // 8]
    return (
        cutoff,
        boundary,
        early[early + cfg["horizon"] <= boundary],
        early[early - L >= boundary],
    )


def pass_batch(net, cfg, inputs, view=None, teachers=None, training=False):
    x, y, mask, origins = inputs
    spec = cfg["network"]
    mixed = cfg["mixed_bf16"]
    if view:
        with amp(mixed):
            mu, sd, target, v = teacher_pass(net, x, y, mask, origins, spec["context"], view)
        return (
            mu,
            target,
            v,
            masked(normal_crps(mu, sd, target), v) + 0.5 * masked((mu - target).square(), v),
        )
    with amp(mixed):
        gate = None
        if teachers is not None and training:
            (mu, sd), gate = net.with_reliability(x, origins)
            scale = None
        else:
            mu, sd, *extra = net(x, origins)
            scale = extra[0] if extra else None
    error = mu - y
    arm = cfg["branch"]
    if arm in ("contrast", "align"):
        e = error / (0.45 + 0.55 * scale.clamp(0.15, 4.0))
        loss = e.square().mean() + 0.3 * error.abs().mean() + 0.18 * normal_crps(mu, sd, y).mean()
    elif arm in ("balanced", "robust"):
        alpha = 0.25 if arm == "balanced" else 0.6
        loss = (
            error.square().mean()
            + alpha * error.abs().mean()
            + 0.25 * normal_crps(mu, sd, y).mean()
        )
    else:
        loss = masked(error.square(), mask) + spec["crps_weight"] * masked(
            normal_crps(mu, sd, y), mask
        )
        loss = loss + spec["mae_weight"] * masked(error.abs(), mask)
    if gate is not None:
        cutoff, history, advanced = teachers
        rows = origins - L >= cutoff
        if rows.any():
            k = spec["context"]
            part = (x[rows], y[rows], None if mask is None else mask[rows], origins[rows], k)
            with torch.no_grad(), amp(mixed):
                m, s, target, ok = teacher_pass(advanced, *part, "future")
                ref = teacher_pass(history, *part, "history")[:2]
            w = gate[rows, k:]
            target_weight = reliability_target((m, s), ref, target, ok)
            transfer, _ = distill_loss(
                (mu[rows, k:], sd[rows, k:]),
                (m, s),
                target,
                ok,
                spec["gate"],
                spec["bandwidth"],
                ref_output=ref,
                predicted_gate=w,
                distance=spec["distance"],
            )
            loss = (
                loss
                + 0.1 * masked((w - target_weight).square(), ok)
                + spec["teacher_weight"] * transfer
            )
    return mu, y, mask, loss


@torch.inference_mode()
def validation(net, data, cfg, ids, view):
    net.eval()
    count = 0
    total = torch.zeros((), device=DEVICE, dtype=torch.float64)
    for origins in ids.split(cfg["batch"]):
        mu, y, mask, _ = pass_batch(net, cfg, (*data.batch(origins), origins), view)
        e = (mu.float() - y).square()
        total += (e if mask is None else e * mask).sum(dtype=torch.float64)
        count += e.numel() if mask is None else mask.sum()
    return float(total / count)


def fit(net, data, cfg, split, epochs, view=None, teachers=None):
    train, val = split
    opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=DEVICE == "cuda")
    gen = torch.Generator(device=DEVICE).manual_seed(cfg["seed"] + 2001)
    best = math.inf
    best_state = None
    for epoch in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(train), generator=gen, device=DEVICE)
        for origins in train[perm].split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            _, _, _, loss = pass_batch(
                net, cfg, (*data.batch(origins), origins), view, teachers, True
            )
            loss.backward()
            opt.step()
        if epoch == 1 or epoch == epochs or epoch % 25 == 0:
            score = validation(net, data, cfg, val, view)
            if not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation score")
            if score < best:
                best = score
                best_state = copy.deepcopy(net.state_dict())
                selected = epoch
            print(view or "student", epoch, "val_mse", score, "best_epoch", selected, flush=True)
    net.load_state_dict(best_state)
    return net.eval().requires_grad_(False)


def train(setting, folder, epochs, output):
    seed()
    cfg = SETTINGS[setting]
    data = Series(cfg["dataset"], cfg["horizon"], folder)
    data.values[torch.as_tensor(data.visibility == 2, device=DEVICE)] = float("nan")
    data.indices[2] = data.indices[2][:0]
    teachers = None
    if cfg["network"]["teacher"] != "none":
        cutoff, boundary, t, v = trainable_folds(data, cfg)

        def teacher(view):
            torch.manual_seed(cfg["seed"])
            net = build(data, cfg, before=boundary)
            return fit(net, data, cfg, (t, v), epochs, view=view)

        teachers = cutoff, teacher("history"), teacher("future")
    torch.manual_seed(cfg["seed"])
    model = MPF(data, cfg)
    fit(model.parent, data, cfg, data.indices[:2], epochs, teachers=teachers)
    fit_output(model, data, cfg["batch"])
    output.mkdir(exist_ok=True, parents=True)
    save_weights(model, output / (setting + ".npz"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("setting", choices=SETTINGS)
    cli.add_argument("--epochs", type=int, default=2000)
    cli.add_argument("--data", type=Path, default=ROOT / "data")
    cli.add_argument("--out", type=Path, default=ROOT / "runs")
    opts = cli.parse_args()
    if opts.epochs <= 0:
        cli.error("epochs must be positive")
    if opts.out.resolve() == (ROOT / "weights").resolve():
        cli.error("Use another folder for retraining.")
    train(opts.setting, opts.data, opts.epochs, opts.out)

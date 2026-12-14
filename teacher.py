"""Teacher views and value-space distillation for marginal Gaussian forecasts."""

import math
from typing import Callable, Optional, Tuple

import torch
from torch import Tensor


Distribution = Tuple[Tensor, Tensor]


def teacher_pass(
    model: Callable[[Tensor, Tensor], Distribution],
    x: Tensor,
    y: Tensor,
    valid: Optional[Tensor],
    origins: Tensor,
    context: int,
    variant: str,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Forecast the suffix using only the observations available to this teacher view."""
    if not 0 <= context < y.shape[1]:
        raise ValueError("teacher context must leave at least one forecast target")
    if valid is None:
        valid = torch.ones_like(y, dtype=torch.bool)
    else:
        valid = valid.bool()

    if variant == "history":
        location, scale = model(x, origins)
        location, scale = location[:, context:], scale[:, context:]
    elif variant in ("future", "shuffled"):
        prefix, observed = y[:, :context], valid[:, :context]
        if variant == "shuffled":
            # Rotation is deterministic and moves every prefix when batch size exceeds one.
            prefix, observed = prefix.roll(1, 0), observed.roll(1, 0)
        prefix = torch.where(observed, prefix, x[:, -1:])
        shifted = torch.cat((x, prefix), dim=1)[:, -x.shape[1] :]
        location, scale = model(shifted, origins + context)
        length = y.shape[1] - context
        location, scale = location[:, :length], scale[:, :length]
    else:
        raise ValueError(f"unknown teacher view: {variant}")

    targets, suffix_valid = y[:, context:], valid[:, context:]
    if location.shape != targets.shape or scale.shape != targets.shape:
        raise ValueError("teacher output and evaluation suffix must have the same shape")
    return location, scale, targets, suffix_valid


def _expected_absolute(mean: Tensor, scale: Tensor) -> Tensor:
    """Return E|Y| for Y ~ Normal(mean, scale²), including the point-mass limit."""
    if mean.dtype in (torch.float16, torch.bfloat16):
        mean, scale = mean.float(), scale.float()
    scale = scale.abs()
    z = (mean / scale.clamp_min(torch.finfo(mean.dtype).eps)).clamp(-16, 16)
    folded = scale * math.sqrt(2 / math.pi) * (-0.5 * z.square()).exp()
    return torch.where(scale > 0, folded + mean * (z / math.sqrt(2)).erf(), mean.abs())


def _crps(distribution: Distribution, y: Tensor) -> Tensor:
    mean, scale = distribution
    if scale.dtype in (torch.float16, torch.bfloat16):
        scale = scale.float()
    return (_expected_absolute(mean - y, scale) - scale / math.sqrt(math.pi)).clamp_min(0)


@torch.no_grad()
def reliability_target(
    teacher_output: Distribution,
    reference_output: Distribution,
    y_suffix: Tensor,
    valid_suffix: Optional[Tensor] = None,
) -> Tensor:
    """Detached fractional CRPS improvement on observed training targets, clipped to [0, 1]."""
    target = y_suffix if valid_suffix is None else torch.where(valid_suffix.bool(), y_suffix, 0.0)
    teacher_score = _crps(teacher_output, target)
    reference_score = _crps(reference_output, target)
    advantage = (reference_score - teacher_score).clamp_min(0) / reference_score.clamp_min(1e-6)
    return advantage if valid_suffix is None else torch.where(valid_suffix.bool(), advantage, 0.0)


def distill_loss(
    student_output: Distribution,
    teacher_output: Distribution,
    y_suffix: Tensor,
    valid_suffix: Optional[Tensor],
    mode: str,
    bandwidth: float,
    *,
    ref_output: Optional[Distribution] = None,
    predicted_gate: Optional[Tensor] = None,
    distance: str = "cdf",
) -> Tuple[Tensor, Tensor]:
    """Return masked mean CDF-distance or W1 loss and mean detached reliability weight.

    A supplied predicted gate uses only history. Without it, reliability modes use
    the observed proper-score advantage as a training-only oracle weight.
    """
    if (
        mode not in ("fixed", "reliable", "adaptive")
        or not math.isfinite(bandwidth)
        or bandwidth < 0
    ):
        raise ValueError(
            "expected fixed, reliable or adaptive with a finite nonnegative bandwidth"
        )
    if distance not in ("cdf", "w1"):
        raise ValueError("expected cdf or w1 distance")
    student_mean, student_scale = student_output
    teacher_mean, teacher_scale = (value.detach() for value in teacher_output)
    if student_scale.dtype in (torch.float16, torch.bfloat16):
        student_scale = student_scale.float()
    if teacher_scale.dtype in (torch.float16, torch.bfloat16):
        teacher_scale = teacher_scale.float()
    valid = (
        torch.ones_like(y_suffix, dtype=torch.bool)
        if valid_suffix is None
        else valid_suffix.bool()
    )
    if mode == "fixed":
        gate = valid.to(dtype=student_mean.dtype)
    elif predicted_gate is not None:
        gate = torch.where(valid, predicted_gate.detach().clamp(0, 1), 0.0)
    else:
        reference = student_output if ref_output is None else ref_output
        gate = reliability_target(teacher_output, reference, y_suffix, valid)
    blur = bandwidth * (1 - gate) if mode == "adaptive" else bandwidth
    if bandwidth:
        student_scale = (student_scale.square() + blur ** 2).sqrt()
        teacher_scale = (teacher_scale.square() + blur ** 2).sqrt()
    delta = student_mean - teacher_mean
    if distance == "cdf":
        spread = torch.linalg.vector_norm(torch.stack((student_scale, teacher_scale)), dim=0)
        error = _expected_absolute(delta, spread) - (student_scale + teacher_scale) / math.sqrt(
            math.pi
        )
        error = error.clamp_min(0)
    else:
        error = _expected_absolute(delta, student_scale - teacher_scale)
    count = valid.sum().clamp_min(1)
    return (torch.where(valid, error, 0.0) * gate).sum() / count, gate.sum() / count

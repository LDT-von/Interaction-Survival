"""Per-period fixed-margin interaction with an additive patient effect removed.

All computations use float64 on the inputs' device. Compute the coefficients on
the full training reference. At evaluation the coefficients must remain fixed.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor


class Correction(NamedTuple):
    hazards: Tensor
    coefficients: Tensor
    mass: Tensor
    grid: Tensor
    total: Tensor
    required: Tensor
    removable: Tensor
    rms: Tensor


_POWERS = (4 / 3, 5 / 3)
_SCALE = 4 / sum(2 * g * (g - 1) * 0.5 ** (g - 2) for g in _POWERS)


def _float_on(x: Tensor, shape, device) -> bool:
    return (
        isinstance(x, Tensor)
        and x.is_floating_point()
        and x.shape == shape
        and x.device == device
    )


def _prepare(s: Tensor, t: Tensor, base: Tensor):
    if (
        not isinstance(s, Tensor)
        or s.ndim != 2
        or min(s.shape) < 1
        or not all(_float_on(x, s.shape, s.device) for x in (s, t, base))
    ):
        raise ValueError("Use aligned floating [N,T] s, t and base on the same device")
    s, t, base = s.double(), t.double(), base.double()
    if not (
        ((s > 0) & (s < 1)) & ((t > 0) & (t < 1)) & ((base > 0) & (base < 1))
    ).all():
        raise ValueError(
            "s, t and base must be finite probabilities strictly inside (0,1)"
        )
    gates = torch.stack(((1 - s) * (1 - t), (1 - s) * t, s * (1 - t), s * t), dim=-1)
    radius = 2 * torch.minimum(base, 1 - base)
    return gates, base, radius


def _cost(shift: Tensor, mass: Tensor) -> Tensor:
    """Worst Task V endpoint centered at 1/2. Natural log and matched curvature."""
    # q +/- shift = 0.5 * (1 +/- u). Use centered formulas near the reference.
    u = 2 * shift
    shannon = u * torch.atanh(u) + 0.5 * torch.log1p(-u.square())
    plus, minus = torch.log1p(u), torch.log1p(-u)
    power = _SCALE * sum(
        0.5**g * (torch.expm1(g * plus) + torch.expm1(g * minus)) for g in _POWERS
    )
    return torch.maximum((mass * shannon).sum(-1), (mass * power).sum(-1))


def apply_correction(
    s: Tensor, t: Tensor, base: Tensor, coefficients: Tensor
) -> Tensor:
    """Predict [N,T] from a frozen [T,4] readout without pooling new patients."""
    gates, base, radius = _prepare(s, t, base)
    if (
        not _float_on(coefficients, (s.size(1), 4), s.device)
        or not (coefficients.abs() <= 0.5).all()
    ):
        raise ValueError(
            "Use finite fitted [T,4] coefficients of magnitude at most 0.5"
        )
    return base + radius * (gates * coefficients.double()).sum(-1)


def correct(
    s: Tensor, t: Tensor, base: Tensor, w: Tensor, theta: Tensor, delta: float = 0.01
) -> Correction:
    """Compute the Task VI correction on all training patients in one pass.

    Inputs s, t, base, w are [N,T]. theta contains signed [T] amplitudes in
    (-1,1). Grid and mass have shape [T,4] ordered 00,01,10,11. The costs
    are per period, measured on the virtual grid. The RMS and the scalar
    tolerance delta are measured on final patient hazard probabilities.

    The projection takes the minimum-norm weighted least-squares solution,
    discarding singular values <= 1e-11 times the largest. Gradients through
    the pseudoinverse assume a locally constant numerical rank. Recompute
    coefficients after changing the gates, amplitude or baseline.
    """
    gates, base, radius = _prepare(s, t, base)
    if not _float_on(w, s.shape, s.device) or w.requires_grad:
        raise ValueError("Use fixed floating [N,T] weights on the same device")
    if not _float_on(theta, (s.size(1),), s.device) or not (theta.abs() < 1).all():
        raise ValueError("Use finite [T] amplitudes theta strictly inside (-1,1)")
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("delta must be a finite nonnegative scalar")
    w, theta = w.double(), theta.double()
    if not ((w >= 0).all() & torch.isfinite(w).all() & (w.amax(0) > 0).all()):
        raise ValueError("Use finite nonnegative weights with support in every period")
    w = w / w.amax(0)
    a = w / w.sum(0)
    mass = (gates * a[..., None]).sum(0)
    if not (mass > 0).all():
        raise ValueError("All four virtual cells must have positive reference mass")
    sign = mass.new_tensor((1.0, -1.0, -1.0, 1.0))
    direction = (mass.amin(1, keepdim=True) / mass) * (0.49 * sign)

    # F^T diag(a) (hazards - base) = 0 requires weights a * radius,
    # not a or a * radius^2. Mask before sqrt to avoid gradients at zero.
    active = a > 0
    scale = torch.where(active, a * radius, 1.0).sqrt() * active
    design = torch.stack((scale, scale * s.double(), scale * t.double()), -1).transpose(
        0, 1
    )
    rhs = (scale * (gates * direction).sum(-1)).T
    fit = (torch.linalg.pinv(design, rtol=1e-11) @ rhs.unsqueeze(-1)).squeeze(-1)
    c0, cx, cz = fit.unbind(1)
    effect = direction - torch.stack((c0, c0 + cz, c0 + cx, c0 + cx + cz), dim=1)
    norm = (2 * effect.abs().amax(1, keepdim=True)).clamp_min(1.0)
    coefficients = theta[:, None] * (effect / norm)
    change = radius * (gates * coefficients).sum(-1)
    rms = torch.linalg.vector_norm(a.sqrt() * change, dim=0)

    # A vanishing projection can leave roundoff even for an exact additive
    # signal. Treat changes below 64 float64 eps in probability as zero.
    visible = rms > 64 * torch.finfo(rms.dtype).eps
    safe_rms = torch.where(visible, rms, 1.0)
    fraction = torch.where(visible, (1.0 - delta / safe_rms).clamp_min(0.0), 0.0)
    raw = theta[:, None] * direction
    total = _cost(raw, mass)
    required = _cost(raw * fraction[:, None], mass)
    return Correction(
        base + change,
        coefficients,
        mass,
        0.5 + raw,
        total,
        required,
        total - required,
        rms,
    )

"""Train a finite probability table while separating complementary and interaction bits.

The reference mass belongs to the training fold. The marginal preservation
guarantee concerns this fixed distribution, not the next minibatch or patient.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .evidence import _entropy_shift
from .model import Prediction
from .pid import _normalized_pid, pid


class SplitPID(NamedTuple):
    shared: Tensor
    unique_x: Tensor
    unique_z: Tensor
    additive_synergy: Tensor
    interaction: Tensor
    signed_root: Tensor

    def targets(self) -> Tensor:
        """Five training coordinates. Only the last uses square-root bits."""
        return torch.stack((*self[:4], self.signed_root), -1)


class AtomObjective(NamedTuple):
    loss: Tensor
    additive_nll: Tensor
    full_nll: Tensor
    alignment: Tensor
    predicted: SplitPID
    target: SplitPID


class AtomGrid(NamedTuple):
    additive: Tensor
    hazards: Tensor
    atoms: SplitPID


def _phi(u):
    small = u.abs() < 1e-3
    v = torch.where(small, 1.0, u).clamp_min(-1.0)
    a = 1 + v
    regular = (a * a.clamp_min(torch.finfo(a.dtype).tiny).log() - v) / v.square()
    r = torch.where(small, u, 0.0)
    # (1+x)log(1+x)-x = x² [1/2 - x/6 + x²/12 - x³/20 + ...]
    return torch.where(
        small, 0.5 + r * (-1 / 6 + r * (1 / 12 + r * (-1 / 20 + r / 30))), regular
    )


def _signed(a, b, t, s):
    # a,b are the additive projection's event and non-event masses.
    # A collapsed interval has identically zero interaction.
    valid = (a > 0).all(-1, keepdim=True) & (b > 0).all(-1, keepdim=True)
    a = torch.where(valid, a, 1.0)
    b = torch.where(valid, b, 1.0)
    flux = torch.where(valid, t, 0.0)
    factor = (_phi(flux * s / a) / a + _phi(-flux * s / b) / b).sum(-1, keepdim=True)
    return (flux * torch.sqrt(factor / math.log(2.0))).squeeze(-1)


def _boundary_root(p):
    """Evaluate a nearly saturated projection without subtracting near-equal masses."""
    sign = p.new_tensor([1.0, -1.0, -1.0, 1.0])
    e, c = p[..., 1].flatten(-2), p[..., 0].flatten(-2)
    plus, minus = torch.where(sign > 0, e, c), torch.where(sign > 0, c, e)
    with torch.no_grad():
        r = plus.amin(-1, keepdim=True)
        d = minus.amin(-1, keepdim=True)
        width = r + d
        # Parameterize the two distances to the feasible endpoints by a
        # logit. Never compute a tiny distance via width - nearly_width.
        log_width = width.clamp_min(0.0).log()
        left0 = (plus - r).log()
        right0 = (minus - d).log()

        def pieces(v):
            return (
                torch.logaddexp(
                    left0, log_width - torch.logaddexp(-v, torch.zeros_like(v))
                ),
                torch.logaddexp(
                    right0, log_width - torch.logaddexp(v, torch.zeros_like(v))
                ),
            )

        lo = torch.full_like(width, -4096.0)
        hi = -lo
        for _ in range(65):
            mid = 0.5 * (lo + hi)
            a, b = pieces(mid)
            up = (a - b).sum(-1, keepdim=True) < 0
            lo, hi = torch.where(up, mid, lo), torch.where(up, hi, mid)
        a, b = pieces((lo + hi) * 0.5)
        actual = torch.cat((plus, minus), -1)
        fitted = torch.cat((a, b), -1)
        # Stabilize the Poisson KL when the masses differ by little. The
        # canceled linear terms sum to zero over the original eight cells.
        log_ratio = torch.where(actual > 0, actual.log() - fitted, 0.0)
        close = (log_ratio.abs() < 0.01) & (actual > 0)
        v = torch.where(close, log_ratio, 0.0)
        small = fitted.exp() * (v + (v - 1) * v.expm1())
        terms = torch.where(close, small, actual * (log_ratio - 1) + fitted.exp())
        bits = terms.sum(-1).clamp_min(0.0) / math.log(2.0)
        direction = (plus.log().sum(-1) - minus.log().sum(-1)).sign()
        root = torch.where(width.squeeze(-1) > 0, direction * bits.sqrt(), 0.0)
    if p.requires_grad:
        # Envelope theorem for the fitted additive cross-entropy.
        mass = torch.cat((plus, minus), -1)
        numerator = ((mass - mass.detach()) * log_ratio).sum(-1)
        root = root + torch.where(
            root.abs() > 1.0e-14,
            numerator / (2 * math.log(2.0) * torch.where(root != 0, root, 1.0)),
            0.0,
        )
    return root


def _projected_counts(p):
    e, c = p[..., 1].flatten(-2), p[..., 0].flatten(-2)
    sign = e.new_tensor([1.0, -1.0, -1.0, 1.0])
    with torch.no_grad():
        d = _entropy_shift(e, c)
    # Implicit derivative of the zero log-odds contrast. No derivative
    # through bisection's discrete branch sequence. First derivatives only.
    a, b = e + d * sign, c - d * sign
    keep = (a > 0).all(-1, keepdim=True) & (b > 0).all(-1, keepdim=True)
    if p.requires_grad:
        aa, bb = torch.where(keep, a, 1.0), torch.where(keep, b, 1.0)
        contrast = ((aa.log() - bb.log()) * sign).sum(-1, keepdim=True)
        slope = (1 / aa + 1 / bb).sum(-1, keepdim=True)
        d = d - (contrast - contrast.detach()) / slope.detach()
        a, b = e + d * sign, c - d * sign
    return a, b, -d, sign


def split_pid(counts: Tensor) -> SplitPID:
    """BROJA bits on [...,2,2,2], split into five nonnegative parts plus orientation.

    The first five terms sum to joint mutual information. Interaction is
    the population gap to the best additive logit, in bits. The squared
    signed root equals interaction. A missing cell permits no independent
    2x2 motion. Gradients are local to positive interiors and fixed branches.
    """
    full = pid(counts)
    if counts.shape[-3:] != (2, 2, 2):
        raise ValueError("split_pid requires a 2 by 2 by 2 table")
    p = counts.double()
    p = p / p.sum((-3, -2, -1), keepdim=True)
    a, b, t, s = _projected_counts(p)
    # A small absolute bisection error need not give small odds error.
    with torch.no_grad():
        contrast = ((a.log() - b.log()) * s).sum(-1)
        ill = (
            (~torch.isfinite(contrast))
            | (contrast.abs() > 1e-10)
            | (a.minimum(b).amin(-1) < 1e-140)
        )
    root = _signed(
        torch.where(ill[..., None], 1.0, a),
        torch.where(ill[..., None], 1.0, b),
        torch.where(ill[..., None], 0.0, t),
        s,
    )
    if ill.any():
        root = root.clone()
        root[ill] = _boundary_root(p[ill])
    return SplitPID(
        full.shared,
        full.unique_x,
        full.unique_z,
        full.synergy - root.square(),
        root.square(),
        root,
    )


def _normalize_mass(mass):
    if not isinstance(mass, Tensor) or mass.is_complex():
        raise TypeError("Use a real tensor for the reference input mass")
    if mass.shape[-2:] != (2, 2) or not mass.numel():
        raise ValueError("Expected [...,2,2] input masses")
    v = mass.double()
    total = v.sum((-2, -1), keepdim=True)
    if not ((v > 0).all() & torch.isfinite(total).all()):
        raise ValueError("Training requires positive supported cells")
    return v / total


def _table(main, eta, mass):
    f = main.new_tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]
    )
    s = main.new_tensor([1.0, -1.0, -1.0, 1.0])
    m = mass.flatten(-2)
    logits = main @ f.T
    base = logits.sigmoid()
    a = m * base
    b = m * (-logits).sigmoid()
    r = torch.where(s > 0, a, b).amin(-1, keepdim=True)
    d = torch.where(s > 0, b, a).amin(-1, keepdim=True)
    # Stable signed movement. Exactly zero at eta=0 with nonzero derivative.
    e = eta[..., None]
    p = torch.exp(-e.abs())
    denom = torch.where(e >= 0, r + d * p, d + r * p)
    numerator = torch.where(
        e >= 0, -torch.expm1(-e.clamp_min(0)), torch.expm1(e.clamp_max(0))
    )
    flux = (r / denom) * d * numerator
    shifted = base + s * flux / m
    if not ((r > 0).all() & (d > 0).all() & torch.isfinite(shifted).all()):
        raise FloatingPointError(
            "Numerically saturated table. Rescale the additive logits."
        )
    ref = _normalized_pid(torch.stack((b, a), -1).reshape(*mass.shape, 2))
    root = _signed(a, b, flux, s)
    values = SplitPID(*ref[:3], ref.synergy, root.square(), root)
    return AtomGrid(
        base.reshape_as(mass), shifted.clamp(0.0, 1.0).reshape_as(mass), values
    )


def atom_grid(main: Tensor, interaction: Tensor, mass: Tensor) -> AtomGrid:
    """Differentiable fixed-margin table from [...,3] additive logits and [...] amplitudes.

    Main entries are intercept, x effect and z effect. The first four
    information values do not depend on the interaction amplitude.
    """
    m = _normalize_mass(mass)
    if any(
        not isinstance(v, Tensor) or not v.is_floating_point()
        for v in (main, interaction)
    ):
        raise TypeError("Use floating main and interaction parameters")
    if (
        main.shape != (*m.shape[:-2], 3)
        or interaction.shape != m.shape[:-2]
        or any(
            v.device != m.device or not torch.isfinite(v).all()
            for v in (main, interaction)
        )
    ):
        raise ValueError("Expected aligned finite [...,3], [...], [...,2,2] tensors")
    return _table(main.double(), interaction.double(), m)


def _ce(p, h):
    h = h.clamp(1e-15, 1 - 1e-15)
    return -(p[..., 1] * h.log() + p[..., 0] * torch.log1p(-h)).sum((-2, -1))


class FiniteAtomHead(nn.Module):
    """Trainable table over two binary concepts, one table per time period.

    Supply fixed positive [T,2,2] training exposure masses. Train with
    objective() on the same [T,2,2,2] table or initialize by from_counts().
    Forward accepts [N,T] high-state probabilities and returns hazards,
    survival, additive hazards and a patient-level shift. No cohort refit.
    """

    def __init__(self, mass: Tensor):
        super().__init__()
        m = _normalize_mass(mass)
        if mass.requires_grad or m.ndim != 3:
            raise ValueError("Expected a fixed [T,2,2] training exposure table")
        self.register_buffer("mass", m)
        self.main = nn.Parameter(m.new_zeros((len(m), 3)))
        self.interaction = nn.Parameter(m.new_zeros(len(m)))

    def table(self):
        return atom_grid(self.main, self.interaction, self.mass)

    @torch.no_grad()
    def set_log_odds_ratio(self, theta: Tensor):
        """Set the signed interaction from conditional training, keeping the main table fixed."""
        if (
            not isinstance(theta, Tensor)
            or theta.is_complex()
            or theta.shape != self.interaction.shape
            or theta.device != self.mass.device
            or not torch.isfinite(theta).all()
        ):
            raise ValueError("Expected a finite [T] contrast on the model device")
        m = self.mass.flatten(-2)
        b = self.table().additive.flatten(-2)
        e, c = m * b, m * (1 - b)
        s = m.new_tensor([1.0, -1.0, -1.0, 1.0])
        t = _entropy_shift(e, c, theta.double()[:, None])
        r = torch.where(s > 0, e, c).amin(-1, keepdim=True)
        d = torch.where(s > 0, c, e).amin(-1, keepdim=True)
        eta = (torch.log1p(t / r) - torch.log1p(-t / d)).flatten()
        eta = torch.where(theta == 0, 0.0, eta)
        if not torch.isfinite(eta).all():
            raise FloatingPointError(
                "Requested interaction exceeds numerical precision"
            )
        prob = atom_grid(self.main, eta, self.mass).hazards
        realized = (torch.logit(prob.flatten(-2)) * s).sum(-1)
        if not torch.allclose(realized, theta.double(), atol=1e-8, rtol=1e-7):
            raise FloatingPointError(
                "Could not resolve the requested log odds contrast"
            )
        self.interaction.copy_(eta)
        return self

    @classmethod
    @torch.no_grad()
    def from_counts(cls, counts: Tensor, *, pseudo: float = 0.5):
        """Analytic inverse on smoothed training cells. pseudo is per outcome per cell."""
        if (
            not isinstance(counts, Tensor)
            or counts.is_complex()
            or counts.requires_grad
            or counts.ndim != 4
            or counts.shape[-3:] != (2, 2, 2)
            or not counts.numel()
        ):
            raise ValueError("Use fixed [T,2,2,2] counts")
        p = counts.double()
        if (
            not math.isfinite(pseudo)
            or pseudo < 0
            or not (
                torch.isfinite(p).all()
                & (p >= 0).all()
                & (p.sum((-3, -2, -1)) > 0).all()
                & ((p + pseudo) > 0).all()
            )
        ):
            raise ValueError(
                "Need observed training mass and strictly positive smoothed counts"
            )
        p = p + pseudo
        p = p / p.sum((-3, -2, -1), keepdim=True)
        net = cls(p.sum(-1))
        a, b, t, s = _projected_counts(p)
        log_odds = a.log() - b.log()
        base = log_odds[:, 0]
        net.main.copy_(
            torch.stack((base, log_odds[:, 2] - base, log_odds[:, 1] - base), 1)
        )
        r = torch.where(s > 0, a, b).amin(-1, keepdim=True)
        d = torch.where(s > 0, b, a).amin(-1, keepdim=True)
        net.interaction.copy_((torch.log1p(t / r) - torch.log1p(-t / d)).squeeze(-1))
        table = net.table().hazards
        if not torch.allclose(table, p[..., 1] / p.sum(-1), rtol=1e-9, atol=1e-10):
            raise FloatingPointError(
                "Table inversion lost precision. Increase smoothing."
            )
        return net

    def objective(
        self, counts: Tensor, *, weights=(1.0, 1.0, 1.0, 1.0, 1.0)
    ) -> AtomObjective:
        """Joint supervision of two risks and five population coordinates.

        counts must include the same pseudo counts used for exposure mass.
        Uniform period average. The last weight multiplies squared error
        in the signed square-root interaction, not a second synergy term.
        """
        if (
            not isinstance(counts, Tensor)
            or counts.shape != (*self.mass.shape, 2)
            or counts.device != self.mass.device
            or counts.requires_grad
        ):
            raise ValueError("Match frozen [T,2,2,2] target counts to the reference")
        target = split_pid(counts)
        p = counts.double()
        p = p / p.sum((-3, -2, -1), keepdim=True)
        if not torch.allclose(self.mass, p.sum(-1), rtol=1e-7, atol=1e-11):
            raise ValueError("Target and fitted exposure masses differ")
        w = torch.as_tensor(weights, device=p.device, dtype=p.dtype)
        if (
            w.requires_grad
            or w.shape != (5,)
            or not ((w >= 0).all() & torch.isfinite(w).all())
        ):
            raise ValueError("Provide five fixed finite nonnegative weights")
        g = self.table()
        align = (g.atoms.targets() - target.targets()).square()
        ce0 = _ce(p, g.additive)
        ce1 = _ce(p, g.hazards)
        value = (ce0 + ce1 + (align * w).sum(-1)).mean()
        return AtomObjective(value, ce0, ce1, align, g.atoms, target)

    def forward(self, x: Tensor, z: Tensor, *, enabled: bool = True) -> Prediction:
        if (
            type(enabled) is not bool
            or any(
                not isinstance(a, Tensor)
                or not a.is_floating_point()
                or a.ndim != 2
                or a.shape[-1] != len(self.mass)
                or a.device != self.mass.device
                or not a.numel()
                or not ((a >= 0) & (a <= 1)).all()
                for a in (x, z)
            )
            or x.shape != z.shape
        ):
            raise ValueError("Expected matched [N,T] probabilities and boolean enabled")
        x, z = x.double(), z.double()
        gates = torch.stack(((1 - x) * (1 - z), (1 - x) * z, x * (1 - z), x * z), -1)
        g = self.table()
        base = (gates * g.additive.flatten(-2)).sum(-1)
        pred = (gates * g.hazards.flatten(-2)).sum(-1) if enabled else base
        return Prediction(pred, (1.0 - pred).cumprod(1), base, pred - base)

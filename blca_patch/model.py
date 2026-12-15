"""Anchored three-period hazard correction with a trainable SupportAtomHead."""

import copy
import math
import torch
from torch import nn
from torch.nn import functional as F

from task6_surv import SupportAtomHead

NAMES = ("R", "Ux", "Uz", "SA", "SI")
ARMS = (
    "full",
    "additive",
    "supervised",
    "x_extra",
    "z_extra",
    "interaction_only",
    *("without_" + k for k in NAMES),
)
STEPS = 30


def counts(x, z, y, w):
    """Independent code draws conditional on a patient. No label imputation."""
    return torch.einsum(
        "ix,iz,itc->txzc", x.double(), z.double(), torch.stack((w * (1 - y), w * y), -1)
    )


def axis(a):
    u = a.double()
    u = u - u.mean(0)
    _, vec = torch.linalg.eigh(u @ u.T)
    direction = vec[:, -1] @ u
    direction *= direction[direction.abs().argmax()].sign()
    scale = (u @ direction).std(unbiased=False)
    if not scale > 1.0e-8:
        raise ValueError("Degenerate starting state")
    return (direction / scale).float()


def code(score):
    center = score.new_tensor([-1.25, 0.0, 1.25])
    return torch.softmax(
        (-((score[:, None].clamp(-3, 3) - center) ** 2) / 0.8).double(), -1
    )


class PatchEncoder(nn.Module):
    """Positive attention over every patch, evaluated through fixed channel sums."""

    def __init__(self, dim):
        super().__init__()
        self.key = nn.Linear(dim, 1, bias=False)
        self.residual = nn.Linear(dim, 1, bias=False)
        nn.init.zeros_(self.key.weight)
        nn.init.zeros_(self.residual.weight)

    def forward(self, x, mass, direction):
        scale = math.sqrt(x.shape[-1])
        logits = self.key(x).squeeze(-1) / scale
        weights = (mass.log() + logits).softmax(-1)
        v = torch.bmm(weights[:, None, :], x).squeeze(1)
        score = v @ direction + 1.25 * (self.residual(v).squeeze(-1) / scale).tanh()
        return code(score), weights


class Branch(nn.Module):
    """Fixed external hazards are passed in separately and never overwritten."""

    def __init__(self, moments, dx, dz, teacher):
        super().__init__()
        for name, v in zip(("mx", "sx", "mz", "sz", "dx", "dz"), (*moments, dx, dz)):
            self.register_buffer(name, v.detach().clone())
        self.wsi = PatchEncoder(len(dx))
        self.rna = nn.Linear(len(dz), 1, bias=False)
        nn.init.zeros_(self.rna.weight)
        self.graph = SupportAtomHead(teacher.mass.reshape(-1, 3, 3))
        with torch.no_grad():
            # Keep the temporal level in the external baseline. Initialize the
            # auxiliary table's level to its own marginal training prevalence.
            rate = (teacher.mass * teacher.hazards).sum(-1)
            self.graph.main[:, 0].copy_(rate.logit())
        self.register_buffer(
            "projection", torch.zeros(len(teacher.mass), 5, dtype=torch.double)
        )

    @staticmethod
    def normalize(v, m, s):
        return torch.where(s > 1e-6, (v - m) / s.clamp_min(1.0e-6), 0.0)

    @classmethod
    @torch.no_grad()
    def start(cls, moments, train, y, w):
        a, m, z = train
        ma, sa, mz, sz = moments
        standardized = cls.normalize(a, ma, sa)
        mean = torch.bmm(m[:, None, :], standardized).squeeze(1)
        z = cls.normalize(z, mz, sz)
        dx, dz = axis(mean), axis(z)
        x0, z0 = code(mean @ dx), code(z @ dz)
        teacher = SupportAtomHead.from_counts(counts(x0, z0, y, w)).target()
        return cls(moments, dx, dz, teacher), teacher

    def encode(self, features):
        a, m, z = features
        z = self.normalize(z, self.mz, self.sz)
        x, attention = self.wsi(self.normalize(a, self.mx, self.sx), m, self.dx)
        score = (
            z @ self.dz
            + 1.25 * (self.rna(z).squeeze(-1) / math.sqrt(z.shape[-1])).tanh()
        )
        return x, code(score), attention

    def components(self, features, training_weights=None):
        x, z, attention = self.encode(features)
        t = len(self.graph.mass)
        table = self.graph.table()
        mx = x @ table.x_logit.reshape(t, 3, 3)[:, :, 0].T
        mz = z @ table.z_logit.reshape(t, 3, 3)[:, 0, :].T
        mixture = self.graph.forward_soft(
            x[:, None].expand(-1, t, -1), z[:, None].expand(-1, t, -1)
        )
        design = torch.cat((torch.ones_like(x[:, :1]), x[:, :2], z[:, :2]), 1)
        if training_weights is not None:
            weighted = training_weights.T[:, None, :] * design.T
            gram = weighted @ design
            rhs = weighted @ mixture.shift.T[..., None]
            coef = torch.linalg.solve(
                gram + 1e-10 * torch.eye(5, dtype=gram.dtype, device=gram.device), rhs
            ).squeeze(-1)
            with torch.no_grad():
                self.projection.copy_(coef)
        else:
            coef = self.projection
        pure = mixture.shift - design @ coef.T
        return mx, mz, 4 * pure, table, x, z, attention

    @staticmethod
    def correction(parts, arm):
        x, z, i = parts[:3]
        if arm == "x_extra":
            return 0.5 * x
        if arm == "z_extra":
            return 0.5 * z
        if arm == "interaction_only":
            return 0.5 * i
        if arm == "additive":
            return 0.5 * (x + z)
        if arm not in ARMS:
            raise ValueError(arm)
        return 0.5 * (x + z + i)

    def forward(self, features, base, arm="full", *, enabled=True):
        if not enabled:
            return base
        if (
            base.shape != (len(features[0]), len(self.graph.mass))
            or not ((base > 0) & (base < 1)).all()
        ):
            raise ValueError(
                "Baseline must be an interior [patient,period] hazard table"
            )
        return (
            base.logit() + self.correction(self.components(features), arm)
        ).sigmoid()


def masks(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ("supervised", "x_extra", "z_extra"):
        return [0.0] * 5
    if arm == "additive":
        return [1.0, 1.0, 1.0, 1.0, 0.0]
    if arm == "interaction_only":
        return [0.0, 0.0, 0.0, 0.0, 1.0]
    return [float(arm != "without_" + k) for k in NAMES]


def objective(model, features, base, y, w, target, arm):
    parts = model.components(features, w)
    g = parts[3]
    shift = model.correction(parts, arm)
    hazard = base.detach().logit() + shift
    ce = F.binary_cross_entropy_with_logits(hazard, y, reduction="none")
    nll = (ce * w).sum() / w.sum()
    terms = torch.cat(
        (
            (g.bits[:, :4] - target.bits[:, :4]).square(),
            (g.root - target.root).square().sum(1, keepdim=True),
        ),
        1,
    ).mean(0)
    alignment = terms @ terms.new_tensor(masks(arm))
    loss = nll + 0.15 * (shift.square() * w).sum() / w.sum() + alignment
    return loss, nll, terms


def train(initial, target, features, base, y, w, arm, steps=STEPS):
    if base.requires_grad or y.shape != w.shape or base.shape != y.shape:
        raise ValueError("Use aligned frozen training tensors")
    model = copy.deepcopy(initial)
    opt = torch.optim.Adam(
        [
            {"params": model.wsi.parameters(), "lr": 0.012},
            {"params": model.rna.parameters(), "lr": 0.012},
            {"params": model.graph.parameters(), "lr": 0.025},
        ]
    )
    trace = []
    maxima = {k: 0.0 for k, _ in model.named_parameters()}
    aux = [0.0] * 5
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        loss, nll, terms = objective(model, features, base, y, w, target, arm)
        if arm == "full" and step in (2, 9, steps - 1):
            for i, v in enumerate(terms):
                grads = torch.autograd.grad(
                    v,
                    tuple(model.graph.parameters()),
                    retain_graph=True,
                    allow_unused=True,
                )
                aux[i] = max(
                    aux[i],
                    math.sqrt(
                        sum(float(g.square().sum()) for g in grads if g is not None)
                    ),
                )
        loss.backward()
        for key, p in model.named_parameters():
            if p.grad is not None:
                maxima[key] = max(maxima[key], float(p.grad.norm()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if step in (0, 9, steps - 1):
            trace.append(
                dict(step=step, nll=float(nll.detach()), loss=float(loss.detach()))
            )
        opt.step()
    model.eval()
    with torch.no_grad():
        # Recompute and retain the projection of the final, post-step model.
        parts = model.components(features, w)
        x, z = parts[4:6]
        residual = (parts[2] * w).T @ torch.cat((x, z), 1)
        error = float(residual.abs().max() / w.sum(0).min())
        if error > 1e-7:
            raise ArithmeticError("Poor marginal projection")
        if arm == "additive" and torch.count_nonzero(model.graph.interaction):
            raise ArithmeticError("Disabled interaction moved")
    return model, dict(
        trace=trace, peak_grad=maxima, alignment_grad=aux, projection_error=error
    )

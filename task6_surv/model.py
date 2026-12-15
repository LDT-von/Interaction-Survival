"""A small trainable reference model. Use the public objectives for an external backbone."""

import math
from typing import NamedTuple

import torch
from torch import nn, Tensor
from .objectives import labels, _main, _interaction, _avg, _nll, _check_probs, _options
from .correction import apply_correction


class Codes(NamedTuple):
    rx: Tensor
    rz: Tensor
    ux: Tensor
    uz: Tensor
    sx: Tensor
    sz: Tensor


class Prediction(NamedTuple):
    hazards: Tensor
    survival: Tensor
    base: Tensor
    shift: Tensor


def _features(x, z):
    for v in (x, z):
        if (
            not isinstance(v, Tensor)
            or v.ndim != 2
            or min(v.shape) < 1
            or not v.is_floating_point()
            or not torch.isfinite(v).all()
        ):
            raise ValueError("Use finite pooled features [patients,features]")
    if x.device != z.device or len(x) != len(z):
        raise ValueError("Match input patient counts and devices")


def _unit(v):
    return v / v.norm(dim=0, keepdim=True).clamp_min(1.0e-12)


class _Side(nn.Module):
    """One-sided codes, no cross-modal attention or routing."""

    def __init__(self, d, t):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(d, dtype=torch.float64))
        self.register_buffer("axis", torch.zeros(d, t, dtype=torch.float64))
        self.main = nn.Parameter(torch.zeros(d + 1, 2 * t, dtype=torch.float64))
        self.pair = nn.Parameter(torch.zeros(d + 1, t, dtype=torch.float64))

    def design(self, x):
        v = (x.double() - self.mean) / self.scale
        return torch.cat([v, torch.ones_like(v[:, :1])], 1)

    @torch.no_grad()
    def init(self, v, y, w, generator):
        self.mean.copy_(v.mean(0))
        scale = v.std(0, unbiased=False)
        self.scale.copy_(torch.where(scale > 1.0e-8, scale, 1.0))
        design = self.design(v)
        # Outcome-aware initialization and a fixed, single-source binary competitor.
        covariance = design[:, :-1].T @ (w * (y - (w * y).sum(0) / w.sum(0))) / w.sum(0)
        self.axis.copy_(_unit(covariance))

        def random_axis():
            noise = torch.randn(
                self.axis.shape, dtype=torch.float64, generator=generator, device="cpu"
            )
            return _unit(noise.to(v.device))

        self.main[:-1].copy_(
            torch.cat([self.axis + 0.2 * random_axis(), self.axis + 0.2 * random_axis()], 1)
        )
        self.pair[:-1].copy_(random_axis())
        return design

    def reference(self, design):
        return (design[:, :-1] @ self.axis > 0).double()

    def main_codes(self, design):
        return (design @ self.main).sigmoid().chunk(2, dim=1)

    def soft(self, design):
        # A tiny floor keeps all four combinations supported.
        return 0.0001 + 0.9998 * (design @ self.pair).sigmoid()


def _step(optimizer, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite objective")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 5.0, error_if_nonfinite=True)
    optimizer.step()


class Task6Head(nn.Module):
    """Separate encoders, a supervised additive baseline, and a fitted correction.

    fit() is train-only. It returns a frozen evaluation head. To train external
    encoders with backpropagation call main_loss and interaction_loss directly.
    """

    def __init__(self, dx, dz, periods):
        super().__init__()
        self.x = _Side(dx, periods)
        self.z = _Side(dz, periods)
        self.readout = nn.Parameter(torch.zeros(4, periods, dtype=torch.float64))
        self.amplitude = nn.Parameter(torch.zeros(periods, dtype=torch.float64))
        self.register_buffer("coefficients", torch.zeros(periods, 4, dtype=torch.float64))
        self.register_buffer("calibrated", torch.tensor(False))

    def _design(self, x, z):
        _features(x, z)
        if x.device != self.readout.device or self.readout.dtype != torch.float64:
            raise ValueError("Keep the head in float64 on the input device")
        if x.shape[1] != len(self.x.mean) or z.shape[1] != len(self.z.mean):
            raise ValueError("Expected the fitted feature widths")
        return self.x.design(x), self.z.design(z)

    def _main_codes(self, a, b):
        rx, ux = self.x.main_codes(a)
        rz, uz = self.z.main_codes(b)
        return rx, rz, ux, uz

    def codes(self, x, z):
        a, b = self._design(x, z)
        return Codes(*self._main_codes(a, b), self.x.soft(a), self.z.soft(b))

    def references(self, x, z):
        """Reproduce the default reference only. Custom reference rows are never stored."""
        a, b = self._design(x, z)
        return self.x.reference(a), self.z.reference(b)

    def _base(self, rx, rz, ux, uz):
        bias, shared, path, rna = self.readout
        logit = bias + shared * (rx + rz - 1) + path * (2 * ux - 1) + rna * (2 * uz - 1)
        return logit.sigmoid().clamp(1.0e-8, 1 - 1.0e-8)

    def forward(self, x, z):
        if not self.calibrated:
            raise RuntimeError("Fit the head before predicting")
        codes = self.codes(x, z)
        b = self._base(*codes[:4])
        p = apply_correction(codes.sx, codes.sz, b, self.coefficients)
        return Prediction(p, (1 - p).cumprod(dim=1), b, p - b)

    @classmethod
    @torch.enable_grad()
    def fit(
        cls,
        x,
        z,
        y,
        w=None,
        *,
        references=None,
        main_steps=90,
        interaction_steps=90,
        lr=0.08,
        seed=7,
        delta=0.01,
        info=0.1,
        removal=0.2,
        gain=0.25,
        margin=0.0,
        pid_weight=1.0,
        stratified=True,
    ):
        """All inputs refer to one complete training fold. Run before validation.

        Use references=(pathology_ref,rna_ref) to supply stronger fixed [N,T]
        high-state probability references. pid_weight=0 disables the main-code
        PID regularizer. info=0 disables the interaction PID regularizer.
        """
        _features(x, z)
        y, w = labels(y, w)
        if len(x) != len(y) or x.device != y.device:
            raise ValueError("Features and outcomes must be aligned on the same device")
        if (
            any(type(i) is not int or i < 1 for i in (main_steps, interaction_steps))
            or not math.isfinite(lr)
            or lr <= 0
            or not math.isfinite(pid_weight)
            or pid_weight < 0
        ):
            raise ValueError(
                "Positive step counts and learning rate, nonnegative PID weight required"
            )
        _options(delta, info, removal, gain, margin)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        net = cls(x.size(1), z.size(1), y.size(1)).to(x.device)
        a = net.x.init(x.detach().double(), y, w, gen)
        b = net.z.init(z.detach().double(), y, w, gen)
        if references is None:
            refs = net.x.reference(a), net.z.reference(b)
        else:
            if len(references) != 2:
                raise ValueError("Supply two frozen references")
            _check_probs(y, *references)
            refs = tuple(v.detach().double() for v in references)
        with torch.no_grad():
            net.readout[0].copy_(torch.logit(((w * y).sum(0) + 0.5) / (w.sum(0) + 1.0)))
        # Stage one. Distinct PID queries, with an additive label predictor.
        opt = torch.optim.Adam([net.x.main, net.z.main, net.readout], lr=lr)
        for _ in range(main_steps):
            codes = net._main_codes(a, b)
            base = net._base(*codes)
            loss = _avg(_nll(base, y, w), w) + 1.0e-4 * net.readout[1:].square().mean()
            if pid_weight:
                loss = loss + pid_weight * _main(*codes, *refs, y, w).loss
            _step(opt, loss)
        net.readout.requires_grad_(False)
        net.x.main.requires_grad_(False)
        net.z.main.requires_grad_(False)
        base = net._base(*net._main_codes(a, b)).detach()
        # Stage two. Keep the control fixed, including its calibration.
        opt = torch.optim.Adam([net.x.pair, net.z.pair, net.amplitude], lr=lr)

        def objective():
            return _interaction(
                net.x.soft(a),
                net.z.soft(b),
                base,
                0.999 * net.amplitude.tanh(),
                y,
                w,
                delta,
                info,
                removal,
                gain,
                margin,
                stratified,
            )

        for _ in range(interaction_steps):
            _step(opt, objective().loss)
        with torch.no_grad():
            result = objective()
            if not torch.isfinite(result.loss):
                raise FloatingPointError("Invalid final calibration")
            net.coefficients.copy_(result.correction.coefficients)
            net.calibrated.fill_(True)
        net.zero_grad(set_to_none=True)
        return net.requires_grad_(False).eval()

    def save(self, path):
        if not self.calibrated:
            raise RuntimeError("Uncalibrated model")
        torch.save({"version": 1, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path, *, device="cpu"):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("version") != 1:
            raise ValueError("Unsupported checkpoint")
        state = payload["state"]
        head = cls(len(state["x.mean"]), len(state["z.mean"]), len(state["amplitude"]))
        head.load_state_dict(state)
        return head.to(device).requires_grad_(False).eval()

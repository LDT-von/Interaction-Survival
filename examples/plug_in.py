"""Standalone CPU example for the installed task6-surv wheel. Simulated data only."""

import io
import json

import torch
from torch import nn
import torch.nn.functional as F

from task6_surv import (
    FiniteAtomHead,
    GuardedOverlay,
    InteractionOverlay,
    alignment_loss,
    conditional_evidence,
    fit_conditional,
    fit_path_weight,
    mix_path_hazards,
    path_gain_evidence,
    observed_counts,
    soft_counts,
)

D = torch.float64
CUTS = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=D)


def simulate(n, seed):
    rng = torch.Generator().manual_seed(seed)
    x, z = torch.randint(2, (2, n), generator=rng)
    h = 0.035 + 0.37 * (x != z)[:, None] * torch.tensor([1.0, 0.9, 0.8], dtype=D)
    # Within an interval, independent administrative censoring comes
    # before the possible failure time. Unknown labels are never set to 0.
    periods = torch.arange(3, dtype=D)
    failure = torch.where(torch.rand(n, 3, generator=rng) < h, periods + 0.6, 5.0).amin(
        1
    )
    censor = torch.where(
        torch.rand(n, 3, generator=rng) < 0.032, periods + 0.2, 4.0
    ).amin(1)
    time = failure.minimum(censor)
    event = failure < censor

    def features(v):
        # The first coordinate is a noisy measurement. Remaining columns
        # simulate unrelated information available to each encoder.
        arr = torch.randn(n, 5, dtype=D, generator=rng)
        arr[:, 0] = 2 * v - 1 + 0.24 * arr[:, 0]
        return arr

    return x, z, features(x), features(z), time, event


def counts(rows):
    x, z, _, _, t, ev = rows
    return observed_counts(x, z, t, ev, CUTS)


def labels(rows):
    t, ev = rows[-2:]
    y = ev[:, None] & (t[:, None] >= CUTS[:-1]) & (t[:, None] < CUTS[1:])
    w = y | (t[:, None] >= CUTS[1:])
    return torch.where(w, y.double(), float("nan")), w.double()


def risk(h, rows):
    y, w = labels(rows)
    return float(
        (w * F.binary_cross_entropy(h, y.nan_to_num(), reduction="none")).sum()
        / w.sum()
    )


def from_observed(obs):
    return FiniteAtomHead.from_counts(
        torch.stack((obs.controls, obs.events), -1)
    ).requires_grad_(False)


def summarize(train, test):
    tx, tz, a, b, *_ = train
    vx, vz, c, d, *_ = test
    y, w = labels(train)
    obs = counts(train)
    strength = fit_conditional(*obs)
    table = from_observed(obs).set_log_odds_ratio(strength)
    # Training-only target from a pair of prespecified, binary concept annotations.
    reference = soft_counts(
        tx[:, None].double().expand_as(w), tz[:, None].double().expand_as(w), y, w
    )
    left = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 1)).double()
    right = nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 1)).double()
    opt = torch.optim.Adam([*left.parameters(), *right.parameters()], lr=0.04)

    def gates(x, z):
        return left(x).sigmoid().expand(-1, 3), right(z).sigmoid().expand(-1, 3)

    for step in range(100):
        s, t = gates(a, b)
        prediction = table(s, t)
        fit = (
            w
            * F.binary_cross_entropy(
                prediction.hazards, y.nan_to_num(), reduction="none"
            )
        ).sum() / w.sum()
        info = alignment_loss(s, t, y, w, reference).loss
        objective = fit + 0.15 * info
        opt.zero_grad(set_to_none=True)
        objective.backward()
        if step == 0:
            norms = [float(branch[0].weight.grad.norm()) for branch in (left, right)]
            assert min(norms) > 0
        opt.step()
    with torch.no_grad():
        pred = table(*gates(c, d))
        disabled = table(*gates(c, d), enabled=False)
        assert torch.equal(pred.base, disabled.hazards)
        # Separately demonstrate the overlay when a frozen baseline supplies
        # strictly out-of-fold probabilities. Binary cuts are fixed by design.
        part = torch.arange(len(tx)) % 3
        oof = torch.empty_like(w)
        for k in range(3):
            fit_rows = tuple(v[part != k] for v in train)
            base = from_observed(counts(fit_rows))
            xx = tx[part == k, None].double().expand(-1, 3)
            zz = tz[part == k, None].double().expand(-1, 3)
            oof[part == k] = base(xx, zz, enabled=False).base
        overlay = InteractionOverlay(3)
        audit = overlay.fit(tx, tz, oof, y, w, cuts=(0.5, 0.5))
        new_base = table(
            vx[:, None].double().expand(-1, 3),
            vz[:, None].double().expand(-1, 3),
            enabled=False,
        ).base
        adjusted = overlay(vx, vz, new_base)
        assert torch.equal(new_base, overlay(vx, vz, new_base, enabled=False))

        # Optional guarded path. For a learned baseline, fit its preprocessing,
        # censoring model and tuning rule from train_idx only. Here the model
        # uses exact binary concepts and the weights are observation indicators.
        def fit_predict(train_idx, predict_idx):
            subset = tuple(v[train_idx] for v in train)
            head = from_observed(counts(subset))
            xx = tx[predict_idx, None].double().expand(-1, 3)
            zz = tz[predict_idx, None].double().expand(-1, 3)
            return head(xx, zz, enabled=False).base, y[predict_idx], w[predict_idx]

        guarded = GuardedOverlay(3)
        decision = guarded.fit(tx, tz, part, fit_predict, cuts=(0.5, 0.5))
        safe = guarded(vx, vz, new_base)
        assert torch.equal(safe, adjusted if decision.enabled else new_base)
        # Optional path comparison keeps a separate amplitude selection set.
        # The installed demonstration evaluates one locked pair on fresh cases.
        aux = simulate(512, 117)
        ax, az = aux[:2]
        a0 = table(
            ax[:, None].double().expand(-1, 3),
            az[:, None].double().expand(-1, 3),
            enabled=False,
        ).base
        weight = fit_path_weight(a0, guarded(ax, az, a0), *aux[-2:], CUTS)
        q = mix_path_hazards(new_base, safe, weight)
        path = path_gain_evidence(new_base, q, *test[-2:], CUTS)
        # Keep preprocessing, concept definitions and cutpoints with the model.
        buf = io.BytesIO()
        torch.save(overlay.state_dict(), buf)
        buf.seek(0)
        frozen = InteractionOverlay(3)
        frozen.load_state_dict(torch.load(buf, weights_only=True))
        torch.testing.assert_close(frozen(vx[:1], vz[:1], new_base[:1]), adjusted[:1])
        # The test concerns the binary annotations, not the learned encoders.
        check = conditional_evidence(*counts(test), theta=strength)
        return dict(
            train=len(tx),
            test=len(vx),
            first_gradient_norms=norms,
            soft_additive_nll=risk(pred.base, test),
            soft_full_nll=risk(pred.hazards, test),
            fixed_additive_nll=risk(new_base, test),
            fixed_overlay_nll=risk(adjusted, test),
            guarded_overlay_nll=risk(safe, test),
            guarded_active=decision.enabled,
            selection_gain=decision.gain,
            selection_se=decision.se,
            path_selection_n=512,
            path_weight=float(weight),
            path_mean_gain_lower95=float(path.lower_mean_gain),
            path_observed_bounds=[
                float(path.lower_observed),
                float(path.upper_observed),
            ],
            max_training_moment_error=float(audit.moment_error.max()),
            binary_path_log_e=float(check.log_e),
            conditional_training_contrast=strength.tolist(),
            max_batch_error=float(
                (adjusted[:1] - frozen(vx[:1], vz[:1], new_base[:1])).abs().max()
            ),
        )


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1251)
    print(
        json.dumps(
            summarize(simulate(1024, 791), simulate(1024, 919)),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

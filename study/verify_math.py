"""Independent numerical checks of the derivation. No training code or torch imports."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.special import xlogy


def entropy(t):
    return -(xlogy(t, t) + xlogy(1 - t, 1 - t)) / np.log(2)


def information(p):
    u = p.reshape(-1, 2)
    mass = u.sum(1)
    keep = mass > 0
    return entropy(u[:, 1].sum()) - mass[keep] @ entropy(u[keep, 1] / mass[keep])


def posterior(m):
    mass = m.sum(1)
    return mass, np.divide(m[:, 1], mass, out=np.zeros_like(mass), where=mass > 0)


def envelope(x, z):
    points = [posterior(x), posterior(z)]
    knots = np.unique(np.r_[0.0, points[0][1], points[1][1], 1.0])

    def calls(t):
        return np.array([m @ np.maximum(v - t, 0) for m, v in points])

    extra = []
    for lo, hi in zip(knots[:-1], knots[1:]):
        dl, dr = [np.diff(calls(k)).item() for k in (lo, hi)]
        if dl * dr < 0 and min(abs(dl), abs(dr)) > 1e-13:
            extra.append(lo + (hi - lo) * dl / (dl - dr))
    knots = np.unique(np.r_[knots, extra])
    slope = []
    for lo, hi in zip(knots[:-1], knots[1:]):
        t = (lo + hi) / 2
        m, v = points[np.argmax(calls(t))]
        slope.append(-m[v > t].sum())
    prob = np.diff(np.r_[-1.0, slope, 0.0])
    assert prob.min() >= -1e-10
    keep = prob > 1e-11
    return knots[keep], prob[keep]


def transport(m, t, w):
    # Feasibility of the martingale construction with exact linear moments.
    n, k = len(m), len(w)
    matrix = np.vstack(
        [np.tile(np.eye(k), (1, n)), np.kron(np.eye(n), np.ones(k)), np.kron(np.eye(n), t)]
    )
    b = np.r_[w, m.sum(1), m[:, 1]]
    result = linprog(
        np.zeros(n * k),
        A_eq=matrix,
        b_eq=b,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10},
    )
    assert result.success and np.max(abs(matrix @ result.x - b)) < 1e-8
    return result.x.reshape(n, k) / w


def check(p):
    x, z = p.sum(1), p.sum(0)
    t, w = envelope(x, z)
    lhs = entropy(x[:, 1].sum()) - w @ entropy(t)
    a, b = transport(x, t, w), transport(z, t, w)
    q = np.einsum("ij,kj,jy->iky", a, b, w[:, None] * np.c_[1 - t, t])
    gap = max(abs(lhs - information(q)), abs(q.sum(1) - x).max(), abs(q.sum(0) - z).max())
    ix, iz = information(x), information(z)
    pid = np.array([ix + iz - lhs, lhs - iz, lhs - ix, information(p) - lhs])
    assert gap < 1e-8 and pid.min() >= -1e-9 and abs(pid.sum() - information(p)) < 1e-9
    return pid, gap


def check_residual(rng):
    def gates(s, t):
        return np.stack([(1 - s) * (1 - t), (1 - s) * t, s * (1 - t), s * t], axis=1)

    g = gates(np.array([0.1, 0.5, 0.9]), np.array([0.2, 0.8, 0.2]))
    raw = g @ np.array([0.2, -0.3, -0.2, 0.3])
    fc = np.array([[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1.0]])
    residual = raw - g @ fc @ np.linalg.lstsq(g @ fc, raw, rcond=None)[0]
    assert np.max(abs(residual)) < 1e-12
    assert np.allclose(raw, [0.08, 0.0, -0.08])
    err = 0.0
    for _ in range(48):
        g = gates(*rng.uniform(size=(2, 80)))
        f = g @ fc
        weights = rng.dirichlet(np.ones(len(g)))
        b = rng.uniform(size=len(g))
        r = 2 * np.minimum(b, 1 - b)
        m = weights @ g
        d = 0.49 * m.min() * np.array([1, -1, -1, 1]) / m
        scale = np.sqrt(weights * r)
        c = np.linalg.lstsq(f * scale[:, None], (g @ d) * scale, rcond=None)[0]
        e = d - fc @ c
        theta = rng.uniform(-1, 1)
        shift = theta * r * (g @ e) / max(1, 2 * np.max(abs(e)))
        norm = np.sqrt(weights @ (shift**2))
        assert (b + shift >= 0).all() and (b + shift <= 1).all()
        assert np.max(abs(f.T @ (weights * shift))) < 1e-12
        frac = rng.uniform(0, 1.5)
        delta = frac * norm
        powers = (4 / 3, 5 / 3)
        mult = 4 / sum(2 * h * (h - 1) * 0.5 ** (h - 2) for h in powers)

        def cost(lam):
            h = 0.5 + lam * theta * d
            return max(
                np.log(2) * m @ (1 - entropy(h)),
                mult * m @ sum(h**k + (1 - h) ** k - 2 * 0.5**k for k in powers),
            )

        limit = 1 / abs(theta)
        sol = minimize_scalar(
            cost,
            bounds=(max(-limit, 1 - frac), min(limit, 1 + frac)),
            method="bounded",
            options={"xatol": 1e-14},
        )
        err = max(err, abs(sol.fun - cost(max(0, 1 - delta / norm))))
    assert err < 1e-7
    return dict(
        raw=raw.tolist(), corrected_max=float(abs(residual).max()), max_cost_error=float(err)
    )


def run():
    rng = np.random.default_rng(906)
    x, z = np.indices((2, 2))
    examples = dict(
        shared=np.eye(2)[:, :, None] * np.eye(2)[x] / 2,
        only_x=np.eye(2)[x] / 4,
        only_z=np.eye(2)[z] / 4,
        xor=np.eye(2)[x ^ z] / 4,
        noise=np.ones((2, 2, 2)) / 8,
        constant=np.eye(2)[x * 0] / 4,
    )
    out = {}
    for i, (key, p) in enumerate(examples.items()):
        ans, _ = check(p)
        np.testing.assert_allclose(ans, np.eye(6, 4)[i], atol=1e-12)
        out[key] = ans.tolist()
    mix = np.array([[[43, 2], [27, 28]], [[2, 3], [3, 42]]]) / 150
    atoms, _ = check(mix)
    assert atoms.min() > 0
    target = 1 - (2 * entropy(0.1) + 1) / 3
    assert abs(atoms[:3].sum() - target) < 1e-12
    out["mixed"] = atoms.tolist()
    for fx in ([0, 0], [0, 1], [1, 0], [1, 1]):
        for fz in ([0, 0], [0, 1], [1, 0], [1, 1]):
            table = np.zeros_like(mix)
            for i, j in np.ndindex(2, 2):
                table[fx[i], fz[j]] += mix[i, j]
            after, _ = check(table)
            if fx[0] != fx[1] and fz[0] != fz[1]:
                np.testing.assert_allclose(after, atoms, atol=1e-12)
            else:
                assert abs(after[3]) < 1e-12
    gaps = []
    for k, cols in [(2, 2), (3, 4), (5, 2), (6, 7)]:
        for _ in range(20):
            p = rng.dirichlet(np.ones(k * cols * 2)).reshape(k, cols, 2)
            gaps.append(check(p)[1])
    # A balanced XOR can be manufactured from (D,Y) and (D,Y).
    # A perfect coarse baseline reveals Y, so every conditional PID is zero.
    xor = examples["xor"]
    for prior in (0, 1):
        cond = xor * np.eye(2)[prior] * 2
        assert abs(check(cond)[0][3]) < 1.0e-12
    return dict(
        order=["R", "Ux", "Uz", "S"],
        bits=out,
        random_cases=len(gaps),
        manufactured_synergy=dict(raw=out["xor"][3], after_perfect_control=0.0),
        max_primal_or_marginal_error=float(max(gaps)),
        correction=check_residual(rng),
    )


if __name__ == "__main__":
    result = json.dumps(run(), indent=2, allow_nan=False)
    Path(__file__).with_name("math_checks.json").write_text(result + "\n", encoding="utf-8")
    print(result)

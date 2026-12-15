"""Paired OOF comparisons, resampling patients with all their periods and pairs."""

import numpy as np
from study.survival import metrics, nll, HORIZONS


def concordance(frame, o, probs, counts):
    risk = 1 - np.cumprod(1 - probs, axis=1)[:, -1]
    t = frame.time.to_numpy()
    left, right = np.nonzero(
        ((frame.event.to_numpy()[:, None] == 1) & (t[:, None] < HORIZONS[-1]))
        & (t[:, None] < t[None, :])
    )
    if not len(left):
        raise ValueError("No comparable pairs")
    w = np.maximum(o.g_obs[left], 0.1) ** -2
    wins = (risk[left] > risk[right]).astype(float) + 0.5 * (risk[left] == risk[right])
    # Pairs between two copies of the same person never satisfy strict time ordering.
    coeff = np.column_stack([w, w[:, None] * wins])
    rows = []
    for start in range(0, len(counts), 128):
        r = counts[start : start + 128]
        sums = (r[:, left] * r[:, right]) @ coeff
        if np.any(sums[:, 0] == 0):
            raise ValueError("Bootstrap sample with no comparable pairs")
        rows.append(sums[:, 1:] / sums[:, 0:1])
    return np.concatenate(rows), wins.mean(0), len(left)


def summarize(frame, o, pred, seed):
    names = list(pred)
    scores = {name: metrics(frame, o, pred[name]) for name in names}
    p = np.stack(list(pred.values()), -1)
    reps = 4000 if seed == 17 else 0
    rng = np.random.default_rng(31019)
    n = len(frame)
    counts = np.vstack((np.ones(n), rng.multinomial(n, np.ones(n) / n, size=reps)))
    costs = (nll(p, o.y[..., None]) * o.w[..., None]).sum(1)
    losses = (counts @ costs) / (counts @ o.w.sum(1))[:, None]
    uno, harrell, pairs = concordance(frame, o, p, counts)
    for j, key in enumerate(names):
        scores[key]["harrell_c_3y"] = float(harrell[j])
        if (
            abs(uno[0, j] - scores[key]["uno_c"]) > 1e-12
            or abs(losses[0, j] - scores[key]["nll"]) > 1e-12
        ):
            raise ArithmeticError("Independent score computation disagrees")

    def compare(new, ref):
        a, b = names.index(new), names.index(ref)
        dc = uno[:, a] - uno[:, b]
        gain = losses[:, b] - losses[:, a]
        result = dict(c_delta=float(dc[0]), nll_gain=float(gain[0]))
        if reps:
            result.update(
                c_ci=np.quantile(dc[1:], [0.025, 0.975]).tolist(),
                nll_ci=np.quantile(gain[1:], [0.025, 0.975]).tolist(),
            )
        return result

    pairs_to_check = [
        ("full", name)
        for name in names
        if name != "full" and not name.startswith("rbf_")
    ]
    pairs_to_check.extend(
        [("rbf_full", k) for k in ("rbf", "rbf_additive", "rbf_off_after_fit")]
    )
    pairs_to_check.extend(
        [
            ("wide_joint", "wide_add"),
            ("additive", "shannon"),
            ("supervised", "shannon"),
            ("interaction_only", "shannon"),
        ]
    )
    return dict(
        metrics=scores,
        pairs=pairs,
        repetitions=reps,
        paired={a + "__" + b: compare(a, b) for a, b in pairs_to_check},
    )

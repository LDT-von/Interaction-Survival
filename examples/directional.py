"""Train five information coordinates and supervise a proposed 2x2 risk table.

Run with python -X utf8 -B -m examples.directional after installing the stats
dependencies. No patient data. The partial labels and comparison table are
fixed examples, not a clinical calibration rule.
"""

import json
import torch
from task6_surv import FiniteAtomHead, DirectionalPolicy, split_pid


def run():
    torch.set_num_threads(1)
    e = torch.tensor([[75.0, 8.0], [8.0, 75.0]], dtype=torch.double)
    c = 83.0 - e
    unknown = torch.full_like(e, 45.0)
    b = torch.full_like(e, 0.5)
    # This is a candidate based on complete labels. Smoothing is confined
    # to its training objective, never to the counts used by the policy.
    reference = (torch.stack([c, e], -1) + 0.5)[None]
    model = FiniteAtomHead(reference.sum(-1))
    opt = torch.optim.Adam(model.parameters(), lr=0.075)
    for step in range(240):
        objective = model.objective(reference)
        opt.zero_grad()
        objective.loss.backward()
        if step == 0:
            gradient = model.interaction.grad.item()
        opt.step()
    proposal = model.table().hazards[0].detach()
    policy = DirectionalPolicy(e, c, unknown, alpha=0.05)
    strict = policy.fit(b)
    result = policy.project(b, proposal, retain=0.25)
    reversed_result = policy.project(b, 1 - proposal)
    x = torch.tensor([0, 0, 1, 1])
    z = torch.tensor([0, 1, 0, 1])
    pred = result.predict(x, z)
    assert torch.equal(pred[:1], result.predict(x[:1], z[:1]))
    assert torch.equal(reversed_result.risk, b)
    assert strict.enabled and result.enabled and gradient < 0
    assert result.lower_nats >= 0.25 * strict.lower_nats - 1e-11
    # Independently known true law for demonstration, never an input to fit.
    truth = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.double)
    true_gain = (
        truth * torch.log(2 * result.risk)
        + (1 - truth) * torch.log(2 * (1 - result.risk))
    ).mean()

    def values(p):
        return [v.item() for v in split_pid(torch.stack([1 - p, p], -1))]

    return dict(
        first_gradient=gradient,
        nominal=proposal.tolist(),
        nominal_atoms_and_signed_root=values(proposal),
        direction_p=result.p_value.tolist(),
        strict_risk=strict.risk.tolist(),
        strict_lower=strict.lower_nats.item(),
        deployed=pred.tolist(),
        deployed_atoms_and_signed_root=values(result.risk),
        projected_lower=result.lower_nats.item(),
        actual_expected_gain=true_gain.item(),
        reversed_active=bool(reversed_result.enabled),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

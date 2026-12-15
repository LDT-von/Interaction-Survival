"""Two estimands for fixed binary codes. No external data or network needed."""

import json
import torch
from task6_surv import CompletionGame, missing_interaction


def run():
    torch.set_num_threads(1)
    # Known event, known no event and unknown counts per cell. Each cell
    # contains 100 subjects. No assumption about the 40 unknown labels.
    event = torch.tensor([[54, 6], [6, 54]])
    control = 60 - event
    unknown = torch.full_like(event, 40)
    game = CompletionGame(event, control, unknown)
    base = torch.full((2, 2), 0.5, dtype=torch.double)
    local = game.fit_margin(base)
    enlarged = CompletionGame(event, control, unknown, alpha=0.05).fit_margin(base)
    oracle = game.solve()
    x, z = torch.tensor([1, 0, 1]), torch.tensor([1, 1, 0])
    pred = local.predict(x, z)
    assert torch.equal(local.predict(x[:1], z[:1]), pred[:1])
    assert local.enabled and not enlarged.enabled
    assert local.deployed_gain > 0 > oracle.upper_nats
    assert torch.equal(oracle.select(base), base) and torch.equal(enlarged.risk, base)
    # A differentiable version, with a single trainable change preserving
    # both margins for this uniform reference. Evaluate the same updated table.
    sign = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.double)
    param = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.double))
    opt = torch.optim.Adam([param], lr=0.02)
    for step in range(300):
        q = base + 0.475 * param.tanh() * sign
        loss = -game.fixed_gain(base, q)
        opt.zero_grad()
        loss.backward()
        if step == 0:
            first = float(param.grad)
        opt.step()
    learned = base + 0.475 * param.detach().tanh() * sign
    assert first < 0 and torch.allclose(learned, local.risk, atol=1e-6, rtol=0)
    return dict(
        predicted=pred.tolist(),
        lower_bits=missing_interaction(event, control, unknown).lower_bits.item(),
        uniform_gain_interval=[oracle.lower_nats.item(), oracle.upper_nats.item()],
        gain_vs_fixed=local.deployed_gain.item(),
        enlarged_enabled=enlarged.enabled.item(),
        initial_gradient=first,
        trained_max_error=float((learned - local.risk).abs().max()),
    )


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

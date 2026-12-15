"""Fixed-budget neural controls. No outer-fold outcome enters optimization."""

import numpy as np
import torch
from torch import nn

from blca_patch.model import Branch, train
from blca_patch.run import subset
from .cox import standard


class Attention(nn.Module):
    def __init__(self, dim, gated):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(dim, 32), nn.ReLU())
        self.key = nn.Linear(32, 16)
        self.gate = nn.Linear(32, 16)
        self.score = nn.Linear(16, 1, bias=False)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(32, 1, bias=False))
        self.gated = gated

    def forward(self, bag):
        h = self.embed(bag)
        key = self.key(h).tanh()
        if self.gated:
            key = key * self.gate(h).sigmoid()
        weights = self.score(key).softmax(1)
        return self.head((h * weights).sum(1))


def fit(net, sets, a, b, epochs=24):
    mask = torch.as_tensor(sets.mask, device=a.device)
    events = torch.as_tensor(sets.deaths, device=a.device)
    net = net.to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.03)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        score = net(a).flatten()
        logden = torch.logsumexp(score[None, :].masked_fill(~mask, -torch.inf), 1)
        cost = (logden - score.index_select(0, events)).mean() + 0.1 * score.square().mean()
        cost.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
    net.eval()
    with torch.no_grad():
        scores = [net(x).flatten().double().cpu().numpy() for x in (a, b)]
    return sets.predict(*scores)


def neural(data, bags, sets, tr, te, seed, epochs=24):
    out = {}
    z = standard(data.c.z[tr], data.c.z[te])
    pathways = standard(*(raw @ data.mapping for raw in z))
    x = standard(data.mean[tr], data.mean[te])
    concat = tuple(np.column_stack([a, b * np.sqrt(a.shape[1] / b.shape[1])])
                   for a, b in zip(x, pathways))
    for name, pair in (("B3_path", pathways), ("B8_concat", concat)):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(pair[0].shape[1], 32), nn.Tanh(),
                            nn.Dropout(0.3), nn.Linear(32, 1, bias=False))
        a, b = (torch.as_tensor(r, dtype=torch.float32) for r in pair)
        out[name] = fit(net, sets, a, b, epochs)
    # Training-patient moments give equal mass to each patient. No label sampling.
    mu, sd = data.c.transform(tr)[:2]
    mu, sd = mu.to(bags.device), sd.to(bags.device)
    def normalized(idx):
        rows = bags.index_select(0, torch.as_tensor(idx, device=bags.device))
        return ((rows - mu) / sd.clamp_min(1e-6)) * (sd > 1e-6)
    a, b = normalized(tr), normalized(te)
    for name, gated in (("B5_attn", False), ("B6_gated", True)):
        torch.manual_seed(seed)
        out[name] = fit(Attention(a.shape[-1], gated), sets, a, b, epochs)
    return out


def interaction(data, tr, te, obs, base_train, base_valid, seed):
    """Frozen OOF offset, shared initialization, retraining and post-fit removal."""
    torch.manual_seed(seed)
    a, b = subset(data.views, tr), subset(data.views, te)
    y, w = map(torch.from_numpy, (obs.y, obs.w))
    initial, teacher = Branch.start(data.c.transform(tr), a, y, w)
    offset, held = map(torch.from_numpy, (base_train, base_valid))
    out, audit = {}, {}
    for arm in ("additive", "supervised", "full"):
        net, record = train(initial, teacher, a, offset, y, w, arm)
        audit[arm] = record
        with torch.no_grad():
            out["B9_" + arm] = net(b, held, arm).numpy()
            if arm == "full":
                if not torch.equal(net(b, held, enabled=False), held):
                    raise ArithmeticError("Disabling the branch changed the backbone")
                off = net(b, held, "additive")
                out["B9_off"] = off.numpy()
                audit["shift_rms"] = float((net(b, held) - off).square().mean().sqrt())
                audit["bits"] = net.components(b)[3].bits.tolist()
    return out, audit

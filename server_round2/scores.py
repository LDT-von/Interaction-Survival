"""Common-patient inference and a compact, aggregate-only server handoff."""

import numpy as np

from blca_patch.scores import concordance
from server_bench.report import within_c
from study.survival import metrics, nll

PAIRS = (
    ("B4_mean", "null"), ("W_dist", "B4_mean"), ("W_rank", "B4_mean"),
    ("W_dist_rank", "W_dist"), ("W_dist_rank", "B4_mean"),
    ("W_rna10", "B4_mean"), ("W_rna10", "B7_add"),
    ("R_add", "B4_mean"), ("R_full", "B4_mean"), ("R_full", "R_add"),
    ("R_full", "R_off"), ("R_full", "B7_add"),
    ("G_full", "B4_mean"), ("G_full", "G_additive"),
    ("G_full", "G_supervised"), ("G_full", "G_off"),
)
ANCHORS = ("B4_mean", "B1_rna", "B7_add")


def parity(current, original):
    errors = {}
    for key in ANCHORS:
        errors[key] = max(abs(current[key][m] - original[key][m]) for m in
                          ("uno_c", "within_c", "nll", "ibs_grid", "absolute_calibration_3y"))
    if not all(err <= 1e-9 for err in errors.values()):
        raise ArithmeticError(("Round-one parity failure", errors))
    return errors


def score(frame, obs, pred, assignment, repetitions):
    keys = list(pred)
    n = len(frame)
    p = np.stack(list(pred.values()), axis=-1)
    rng = np.random.default_rng(31019)
    counts = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=repetitions)])
    costs = (nll(p, obs.y[..., None]) * obs.w[..., None]).sum(1)
    losses = (counts @ costs) / (counts @ obs.w.sum(1))[:, None]
    c, harrell, pairs = concordance(frame, obs, p, counts)
    within = within_c(frame, obs, p, assignment)
    results, comparisons = {}, {}

    def interval(vec):
        return np.quantile(vec[1:], [0.025, 0.975]).tolist()

    for j, key in enumerate(keys):
        m = metrics(frame, obs, pred[key])
        np.testing.assert_allclose([m["uno_c"], m["nll"]], [c[0, j], losses[0, j]],
                                   rtol=0, atol=1e-12)
        results[key] = dict(m, within_c=float(within[j]), harrell_c_3y=float(harrell[j]))
        if repetitions:
            results[key]["c_ci"] = interval(c[:, j])
    for new, old in PAIRS:
        i, j = keys.index(new), keys.index(old)
        dc, dl = c[:, i] - c[:, j], losses[:, j] - losses[:, i]
        row = dict(dc=float(dc[0]), gain=float(dl[0]))
        if repetitions:
            row.update(c_ci=interval(dc), nll_ci=interval(dl))
        comparisons[f"{new} vs {old}"] = row
    return dict(metrics=results, paired=comparisons, pairs=pairs, bootstrap=repetitions)


def render(results, total, revision):
    primary = results[17]
    n = len(results)
    status = "完成" if n == total else "阶段结果"
    lines = [
        f"# BLCA 第二轮 · {status} · {n}/{total} 个种子",
        f"提交 {revision}，种子 {list(results)}。原训练组 159 人，三年内事件 62。",
        "合成检查、输入摘要、已完成种子的 B4、B1、B7 回放均通过。",
        "主分析为种子 17。其余重复检查划分敏感性，所有平均值按种子等权。",
        "",
        "|模型|主 Uno C|主 NLL|平均 C|各种子 C 范围|平均 NLL|平均折内 C|平均 IBS|平均校准绝对误差|C≥0.70|",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, main in primary["metrics"].items():
        rows = [res["metrics"][key] for res in results.values()]
        c = np.array([r["uno_c"] for r in rows])
        cells = [key, f"{main['uno_c']:.5f}", f"{main['nll']:.5f}", f"{c.mean():.5f}",
                 f"{c.min():.4f}–{c.max():.4f}"]
        cells.extend(f"{np.mean([r[k] for r in rows]):.5f}" for k in
                     ("nll", "within_c", "ibs_grid", "absolute_calibration_3y"))
        lines.append("|" + "|".join(cells) + f"|{int((c >= 0.70).sum())}/{n}|")
    lines += [
        "", "ΔC 为前者减后者，NLL 改善为后者减前者。两列均以正为优。",
        "主种子 95% 边际区间来自 4000 次固定预测的配对患者重采样。",
        "", "|比较|主 ΔC [区间]|主 NLL 改善 [区间]|平均 ΔC|平均 NLL 改善|同时改善|",
        "|---|---|---|---|---|---|",
    ]
    for name, main in primary["paired"].items():
        rows = [res["paired"][name] for res in results.values()]
        wins = sum(r["dc"] > 0 and r["gain"] > 0 for r in rows)
        dc = np.mean([r["dc"] for r in rows])
        gain = np.mean([r["gain"] for r in rows])
        cells = [name]
        for k, ci in (("dc", "c_ci"), ("gain", "nll_ci")):
            lo, hi = main[ci]
            cells.append(f"{main[k]:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        lines.append("|" + "|".join(cells) + f"|{dc:+.5f}|{gain:+.5f}|{wins}/{n}|")
    folds = [f for res in results.values() for f in res["folds"]]
    gamma = np.array([f["residual"]["gamma"] for f in folds])
    alpha = np.array([f["residual"]["rna_full"] for f in folds])
    small = abs(gamma) <= 1e-8
    rms = np.mean([f["residual"]["interaction_rms"] for f in folds])
    lines += [
        "", f"共 {len(folds)} 个外折，R_full 交互系数正、近零、负的折数依次为 "
        f"{sum(gamma > 1e-8)}、{sum(small)}、{sum(gamma < -1e-8)}。",
        f"两个系数均近零的折数为 {sum(small & (abs(alpha) <= 1e-8))}。"
        f"关闭交互的平均折内危险概率均方根变化为 {rms:.6f}。",
        "R 为冻结 B4 的两系数校正，G 为交叉拟合分数上的原五项信息头。"
        "add 或 additive 表示去交互重训，off 表示训练后关交互。",
        "同一训练名单上的开发分析。区间不涵盖重新训练或多重选择。"
        "折数不是独立样本量，预测结果也不能确认生物学因果。",
    ]
    return "\n".join(lines) + "\n"

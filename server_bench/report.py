"""Paired, patient-level comparisons on fixed out-of-fold predictions."""

from collections import Counter
import numpy as np

from blca_patch.scores import concordance
from study.survival import HORIZONS, metrics, nll

PAIRS = [
    ("B7_add", "shannon"), ("inner_pick", "shannon"),
    ("B7_add", "B1_rna"), ("B7_add", "B4_mean"),
    ("B9_full", "B7_add"), ("B9_full", "B9_additive"),
    ("B9_full", "B9_supervised"), ("B9_full", "B9_off"),
    ("B9_full", "shannon"),
]


def within_c(frame, obs, p, folds):
    t = frame.time.to_numpy()
    first, second = np.nonzero(
        ((frame.event.to_numpy() == 1) & (t < HORIZONS[-1]))[:, None]
        & (t[:, None] < t[None, :]) & (folds[:, None] == folds[None, :])
    )
    if not len(first):
        raise ValueError("No within-fold comparisons")
    scores = 1 - np.cumprod(1 - p, axis=1)[:, -1]
    diff = scores[first] - scores[second]
    weight = np.maximum(0.1, obs.g_obs[first]) ** -2
    return np.average((diff > 0) + 0.5 * (diff == 0), axis=0, weights=weight)


def summarize(frame, obs, pred, assignment, repetitions):
    names = list(pred)
    p = np.stack(list(pred.values()), axis=-1)
    n = len(frame)
    rng = np.random.default_rng(31019)
    counts = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, size=repetitions)])
    costs = (nll(p, obs.y[..., None]) * obs.w[..., None]).sum(1)
    losses = (counts @ costs) / (counts @ obs.w.sum(1))[:, None]
    uno, harrell, pairs = concordance(frame, obs, p, counts)
    within = within_c(frame, obs, p, assignment)
    scores = {}
    for j, key in enumerate(names):
        m = metrics(frame, obs, pred[key])
        if not np.allclose([m["uno_c"], m["nll"]], [uno[0, j], losses[0, j]],
                           rtol=0, atol=1e-12):
            raise ArithmeticError("Disagreement between score implementations")
        scores[key] = dict(m, harrell_c_3y=float(harrell[j]), within_c=float(within[j]))
        if repetitions:
            scores[key]["uno_ci"] = np.quantile(uno[1:, j], [0.025, 0.975]).tolist()
    comparisons = {}
    for new, ref in PAIRS:
        i, j = names.index(new), names.index(ref)
        dc, dl = uno[:, i] - uno[:, j], losses[:, j] - losses[:, i]
        result = dict(c_gain=float(dc[0]), nll_gain=float(dl[0]))
        if repetitions:
            result["c_ci"] = np.quantile(dc[1:], [0.025, 0.975]).tolist()
            result["nll_ci"] = np.quantile(dl[1:], [0.025, 0.975]).tolist()
        comparisons[new + " vs " + ref] = result
    return dict(metrics=scores, paired=comparisons, pairs=pairs, bootstrap=repetitions)


def ci(bounds):
    return f"[{bounds[0]:+.4f}, {bounds[1]:+.4f}]"


def render(results, total, device, revision):
    primary = results[17]
    n = len(results)
    status = "完成" if n == total else "阶段结果"
    lines = [
        f"# BLCA 第一轮 · {status} · {n}/{total} 个种子",
        f"代码 {revision}，MIL 设备 {device}，种子 {list(results)}。仅原训练组 159 人。",
        "输入摘要、合成自检和已完成种子的旧模型回放均通过。每次五折，每人一次折外预测。",
        "主分析为种子 17 的三年 Uno C 和 IPCW 区间 NLL。其余种子只检查划分敏感性。",
        "C 越大越好，NLL、IBS、校准绝对误差越小越好。折内 C 只比较同折患者。",
        "",
    ]
    if "B0_clinical" not in primary["metrics"]:
        lines += ["B0 临床基线未运行，缺少指定格式的基线临床表。", ""]
    lines += [
        "|模型|主 C [95%区间]|主 NLL|平均 C|平均 NLL|平均折内 C|平均 IBS|平均三年校准误差|C≥0.70 次数|",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, main in primary["metrics"].items():
        rows = [result["metrics"][name] for result in results.values()]
        cells = [f"{main['uno_c']:.4f} {ci(main['uno_ci'])}", f"{main['nll']:.5f}"]
        cells.extend(f"{np.mean([row[key] for row in rows]):.5f}"
                     for key in ("uno_c", "nll", "within_c", "ibs_grid", "absolute_calibration_3y"))
        hits = sum(row["uno_c"] >= 0.70 for row in rows)
        lines.append(f"|{name}|" + "|".join(cells) + f"|{hits}/{n}|")
    lines += [
        "", "两列增益都以正为优。区间按主种子固定预测配对重采样 4000 次。",
        "", "|前者相对后者|主 ΔC [95%区间]|主 NLL 改善 [95%区间]|同时改善次数|",
        "|---|---|---|---|",
    ]
    for pair, main in primary["paired"].items():
        rows = [result["paired"][pair] for result in results.values()]
        wins = sum(row["c_gain"] > 0 and row["nll_gain"] > 0 for row in rows)
        lines.append(f"|{pair}|{main['c_gain']:+.4f} {ci(main['c_ci'])}|"
                     f"{main['nll_gain']:+.4f} {ci(main['nll_ci'])}|{wins}/{n}|")
    choices = Counter(f"{fold['selected']}@{fold['penalty']}" for result in results.values()
                      for fold in result["folds"])
    lines += [
        "", f"内折按 NLL 选中的模型和正则系数分布为 {dict(choices)}。",
        "B9 固定使用 B7。additive 为重新训练去交互，off 为完整训练后关交互，"
        "supervised 为保留交互去掉五项对齐损失。",
        "同一批患者重复划分。区间未计入重训或多重比较，不代表独立测试结果。"
        "信息分量的数值无法证明生物学机制。",
    ]
    return "\n".join(lines) + "\n"

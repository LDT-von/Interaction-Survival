# 接入现有模型 · task6-surv 0.2.0

**可选的多状态严格对照。** 随仓库源码提供的 [GraphCompletionGame](study/block_game.py) 把每种可能的完整事件表分别交给可重拟合的加性模型。给定固定的格质量和事件率区间，直接训练最坏超额对数损失。只比较单个二元终点。正的改善下界仅针对给定盒子，统计覆盖需另外建立。详见[配对构造](study/BRIDGE.md)。

~~~python
import torch
from study.block_game import GraphCompletionGame

m = torch.ones(2, 3, dtype=torch.float64)
lo = torch.tensor([[.80, .12, .80], [.12, .80, .12]], dtype=m.dtype)
game = GraphCompletionGame(m, lo, lo + .04)
logits = torch.nn.Parameter(torch.zeros_like(m))
opt = torch.optim.Adam([logits], lr=.08)
for _ in range(100):
    opt.zero_grad()
    loss = game(logits)
    loss.backward()
    opt.step()

trained_gain = -game(logits.detach()).item()
best = game.solve()
chosen = best.select(torch.full_like(m, .5))
print(trained_gain, best.lower_nats, best.upper_nats)
~~~

上例中 trained_gain 只评价优化器训练出的预测。chosen 采用数值求解器的表，若其下界未过零则使用指定的回退概率。接入外部网络时使用该网络在固定状态格上的 logits。切勿把求解器的收益保证移到另一个拟合网络上。

仅供研究。默认建议先用已有预测器，部署时先将交互关掉。在训练内预留的选择集满足启用规则后才用自动开关，另用完整独立队列评价。仅在这个研究工程里做开发判断，不刻画某位患者的治疗效果。

[完整可执行示例](examples/plug_in.py) · [BLCA 接入与结果](blca_patch/RESULTS.md)

| 你已有的数据 | 建议入口 | 实际学习或检验的对象 |
|---|---|---|
| 病理和 RNA 各一个预定义概念，能按索引重训现有基线 | GuardedOverlay | 基线之外的交互偏移和是否启用 |
| 已有严格折外基线预测，选择规则自行实现 | InteractionOverlay | 四格交叉 log odds 修正与训练边缘校准 |
| 有二元参考概念、两侧可学习特征、事件和权重 | FiniteAtomHead、alignment_loss | 同一张信息表的目标与两个单侧编码器 |
| 只需观察同一张二元结局表 | pid、split_pid、encoding_audit | 观察信息值、协同拆分、局部编码损失 |
| 需要对任意缺失做保守检验 | observed_counts、fit_conditional、conditional_evidence | 固定两项二元输入下，各期加性 logit 的整体零假设 |
| 研究某一累计时点的可辨识性 | missing_interaction、confidence_interaction | 完整结局的交互信息识别区间及保守置信区间 |
| 两套已定的入组危险率曲线 | path_gain_bounds、fit_path_weight、mix_path_hazards、path_gain_evidence | 一位失访患者对应同一可能事件时间时，候选相对于基线的完整路径增益 |

## 一　建议接口与隔离规则

每人一行，先按患者分组，所有组织切片、模态和重复记录必须同折。x、z 是已确定方向的单侧连续概念 [N]，只能看入组信息。若要先从高维特征学习概念，固定的预训练变换必须独立于本次评估。不能在全体开发患者上用结局学习一对概念，再用这些概念声称有折外训练。若每折学习了不同概念，需单独设计嵌套切分和概念对齐，通用回调只负责基线及权重。

以下是现有训练系统需要实现的接口。可直接运行的模拟实现见示例中的 fit_predict。fold 是训练集内整型分组，至少三个非空折，0 表示独立选择折，至少两人。inner_fold 可选，用全长 [N] 指明其余训练患者做候选校准时如何再分组，选择折位置的值会被忽略。省略时沿用非零组。原方案在非零组内部又重新划成三折。

~~~python
from task6_surv import GuardedOverlay

gate = GuardedOverlay(periods=T).to(x.device)
def fit_predict(fit_idx, predict_idx):
    base = train_baseline(fit_idx)  # 只在这批人内拟合、调参
    nuisance = fit_censoring(fit_idx)
    b = base.predict_hazards(predict_idx)
    y, w = nuisance.targets(predict_idx)
    return b.detach(), y.detach(), w.detach()

audit = gate.fit(x, z, fold, fit_predict, inner_fold=inner_fold)
base = train_baseline(all_training_indices)
h0 = base.predict_hazards(new_indices)
h = gate(x_new, z_new, h0)
survival = (1 - h).cumprod(dim=1)
~~~

* 回调收到训练子集和预测子集的整型位置向量。以 predict_idx 顺序返回三个同设备张量 [人数,T]。基线提供 **(0,1) 内的区间条件危险率**，不要传 logit、累计死亡率、Cox 风险分数或累计生存概率。y=1 代表本期事件，0 代表完整度过本期。w 为固定非负权重，未确定和已不在险的位置设 0，零权重处可为 NaN 标签。各期需有正权重支持。不同折的观察掩码和事件定义须一致，权重数值可变化。
* 回调必须重新创建模型。缺失填补、特征缩放、特征选择、校准及超参数选择仅使用 fit_idx。函数能隔离索引并检查形状与部分标签冲突，无法发现回调在闭包中读取外部真值、重复患者换 ID 或全队列预处理。分组、入组规则和数据版本由调用者负责。
* 先仅用非选择折训练一套候选修正。对选择折的每个人，把所有时期的加权对数损失差相加为 $d_i$，总权重为 $w_i$。取 $g=\sum d_i/\sum w_i$，$se=\sqrt{n}\,\mathrm{sd}(d_i-gw_i)/\sum w_i$，标准差分母为 $n-1$。当 $g>se+10^{-14}$ 才开启，极小项用于处理浮点并列。单个开关对所有时期生效。之后用全训练集的折外概率重拟合修正。选择规则是经验回退策略，无法保证将来获益。原实验同一规则的 15 折和 9 份预测摘要对齐记录见独立审计。
* audit 有 enabled、gain、se、selection_n、candidate、final 字段。最后两项为训练汇总，含 theta、supported、moment_error 等。调用 gate 默认使用已保存的开关。enabled=False 原样回传 h0，enabled=True 用于始终启用对照。每期若缺一个格则该期仍回传基线。请将基线和本模块一起冻结。开关不能由评价集结果决定。

## 二　已有折外概率时

~~~python
from task6_surv import InteractionOverlay

layer = InteractionOverlay(T).to(x.device)
audit = layer.fit(x, z, baseline_oof, y, w)
h = layer(x_new, z_new, baseline_new, enabled=chosen_inside_training)
~~~

默认在当前训练人群取两侧中位数，严格大于切点为高组。二元概念事先固定时传 cuts=(0.5,0.5)。格序 00、01、10、11，交叉符号为 +、−、−、+。对事件和完整无事件各加 0.5，计算观察与基线的四格交叉对数优势差，再按先验精度 1 收缩，求偏移使**训练折外概率按权重汇总后的行列预测边缘不变**。这不要求每人的风险不变，也不能保证换一批病人、重拟合基线后这些边缘仍相同。权重的整体倍数影响先验的相对强度。

仅为了受控消融，可传 project=False、prior_precision=0 或 estimator="supervised"。这个拟合步骤不用 autograd。若需端到端训练两侧网络，使用下一节。回退直接关闭修正和重训基线是两种不同的比较。

## 三　把信息分解放进损失函数

以 [T,2,2,2] 非负表 C 为例。后三个轴为 x、z、y，每个状态对应 0 或 1，时间期之间分别归一化。每一期都算在同一张表上。R 为共有，U_X、U_Z 为独有，S_A 为最优加性表中仍然存在的协同，S_I 为去掉所有非加性交互损失的信息。五项的单位均为 bit。训练最后一个坐标使用 $J=\operatorname{sign}(t)\sqrt{S_I}$，单位为 $\sqrt{\mathrm{bit}}$。交换任意一侧标签会翻转 J 的符号。

~~~python
import torch
from task6_surv import FiniteAtomHead, split_pid, alignment_loss, soft_counts

reference = soft_counts(anchor_x, anchor_z, y, w).detach()
bits = split_pid(reference)
table = FiniteAtomHead.from_counts(reference, pseudo=0.5)
s = encoder_x(features_x).sigmoid()
t = encoder_z(features_z).sigmoid()
p = table(s, t)
penalty = alignment_loss(s, t, y, w, reference)
loss = patient_nll(p.hazards, y, w) + 0.15 * penalty.loss
loss.backward()
~~~

这里 anchor_x、anchor_z、s、t、y、w 都是 [N,T]。anchor 为预先确定方向的训练概念标签或概率。两个编码器必须各自只访问本侧，示例权重 0.15 未做临床标定。patient_nll 应按 w 加权并在计算之前安全替换被掩码的 NaN。若只训练编码器，将 table.requires_grad_(False) 并只把编码器参数交给优化器。若拟合表本身，则使用下面的饱和表目标。

~~~python
target = reference.double() + 0.5
head = FiniteAtomHead(target.sum(-1))
opt = torch.optim.Adam(head.parameters(), lr=0.05)
for step in range(200):
    obj = head.objective(target)
    opt.zero_grad(set_to_none=True)
    obj.loss.backward()
    opt.step()
trained = head.table()
~~~

* 分析可用零格。训练需正质量，伪计数会改变目标。解析拟合和迭代拟合应比较同一伪计数。使用固定 reference 时，不能让它的梯度和被训练编码器共用一条路径。拆分与有符号根证明见[数学稿](study/ATOMS.md)。
* p.hazards、p.base、p.shift、p.survival 均为 [N,T]。只切换交互参数时的前四项保持性属于训练参考表。对软门混合后的个体风险、编码器变动和新队列不自动成立。三项加性参数没有“各自对应一个纯分支”的唯一解释。信息损失单独不能确定编码方向。
* 没有外部概念锚时可用原有 retention_loss 或普通监督。不要把目标表从测试标签或当前计算出的可变预测中反推出再做自证。每个训练小批各自算信息再平均，通常不等于全训练表的结果。需缓存特征或聚合全参考计数。
* pid 允许两侧多状态，split_pid 的可训练精确拆分针对 2×2×2。后验并列、切点改变、稀疏边界和活跃集改变处的梯度按代码约定，不能当作处处唯一的解析导数。

## 四　单独做保守检验

~~~python
from task6_surv import observed_counts, fit_conditional, conditional_evidence
train = observed_counts(x0, z0, time0, event0, edges)
test = observed_counts(x1, z1, time1, event1, edges)
theta = fit_conditional(*train)
result = conditional_evidence(*test, theta=theta)
print(result.log_e, result.reject, result.lower_nats_per_patient)
~~~

x0、z0 等是固定的二元入组状态 [N]，event 为死亡 1 或删失 0，time 与从 0 递增的 edges [T+1] 同单位。进入 [左,右) 之前已死亡者不再计入，右端点的事件属于下一期。已被删失而未来状态未知的人应继续计入不确定集合。三个表都是实际人数，**禁止 IPCW、软权重、伪计数和患者复制**。

检验给定固定概念后潜在完整事件过程的独立患者、分期同格同风险模型。需要训练与评价患者独立。参数、阈值和输入在评价前固定。conditional_loss 可以对参数训练，不能据同一张表上最好的训练得分给出显著性。整条路径只检验一次。检验不拒绝可来自有效信息不足或模型确实加性。预先固定尺度的备择与默认概率混合是不同检验，禁止事后挑较强的一种。

对于某个固定的累计终点，先重新统计在此之前已发生、已完整观察到终点、失访三类，调用 missing_interaction 或 confidence_interaction。后者另需 SciPy 与格内二项抽样假设。各累计时点不可作为相互独立的患者路径相乘。详见[部分识别](study/PARTIAL.md)和[条件检验](study/CONDITIONAL.md)。

## 五　直接比较两套预先固定的模型

~~~python
from task6_surv import (
    path_gain_bounds, fit_path_weight, mix_path_hazards, path_gain_evidence
)

weight = fit_path_weight(b_select, h_select, t_select, e_select, edges)
q = mix_path_hazards(b_eval, h_eval, weight)
interval = path_gain_bounds(b_eval, q, t_eval, e_eval, edges)
result = path_gain_evidence(b_eval, q, t_eval, e_eval, edges)
print(interval.lower.mean(), interval.upper.mean())
print(result.log_e, result.reject, result.lower_mean_gain)
~~~

b 与 h 是来自相同患者、相同网格、同一时间起点的两组危险率 [N,T]。两套预测均只能用入组时信息。选择集和评价集必须分开。时间、事件向量形状 [N]，网格 [T+1]。可额外批量计算独立实验，前导维要一致。拟合幅度在 [0,0.95] 内最大化选择集在所有可能结局下的最小平均改善。恢复部署时只需要保存这个标量和两套预测的生成规则。mix_path_hazards 对完整路径做凸组合，会按每期生存情况重算权重。

若要直接训练候选网络，可在训练集上最小化 -path_gain_bounds(b.detach(), h, time, event, edges).lower.mean()。它是最坏相容路径上的目标，失访严重时往往偏向回退。须另报普通监督对照。区间是样本潜在取值范围。result.lower_mean_gain 才是给定输入、独立潜在路径假设下的单侧期望增益下界。不可把交叉拟合的相关评价结果堆起来做这项检验。单位为 nat/入组患者，见[证明](study/PATH_VALUE.md)。

## 六　有未知标签时，给已有四格模型加保护

这个入口只适用于一个固定二元终点。比如诊断后三年内是否死亡。每人只在概念 X、Z 的一个组合内出现一次。四格顺序为 00、01、10、11。每格计数分为已知事件、已知到期无事件、到期前失访。后者不能填成未死亡。以下最小示例的固定格权都为 1/4。安装 stats 依赖组后运行。

~~~python
import torch
from task6_surv import DirectionalPolicy, FiniteAtomHead

e = torch.tensor([[75, 8], [8, 75]])
c = 83 - e
u = torch.full_like(e, 45)
b = torch.full((2, 2), 0.5, dtype=torch.float64)

# 可以改成外部模型提供的四格概率 z。伪计数只用于训练候选。
model = FiniteAtomHead.from_counts(torch.stack((c, e), -1)[None], pseudo=0.5)
z = model.table().hazards[0].detach()
policy = DirectionalPolicy(e, c, u, alpha=0.05)
strict = policy.fit(b)
fit = policy.project(b, z, retain=0.25)
print(fit.risk, fit.enabled, fit.lower_nats, fit.p_value)
print(fit.predict(torch.tensor([0, 0, 1]), torch.tensor([0, 1, 1])))
~~~

示例中 z 的对角风险约 0.899，最大化下界约为 0.536，受约束的候选约为 0.566。调换候选方向会关闭修正。前两个输入各为取值 0 或 1 的硬概念。训练过程中可以用软概率，但不能把软频数、IPCW 权重或加入伪计数的参数表送进 DirectionalPolicy。实际应用每格至少应有一个患者，否则退回基线。

| 接口 | 含义与返回 |
|---|---|
| policy.fit(b) | 在两个方向分别使保守下界最大，只在方向和实际收益都过线时开启。默认限制在到概率边界距离的 95% 内 |
| policy.project(b,z,retain=0.25) | 将候选 z 做 KL 投影，不超出其建议幅度。在有可行解时，保留最佳下界超过 margin 的部分至少 25%。候选主效应和原始患者输出不继承保证 |
| policy(b,fractions) | 可反传的两方向收益下界。输入最后一维为正、负方向各自的可用幅度比例，取值在 [0,1) 内。输出尚未做方向检验 |
| policy.decide(b,fractions) | 检查传入的精确幅度、方向和实际预测的下界。用于外部网络训练后的最后一次决策 |
| fit.risk、fit.predict(x,z) | 实际可用的四格概率与按患者查表结果。关闭时恰好返回原表。这里 x,z 指硬概念，和前面表示候选表的 z 用途不同 |
| fit.lower_nats、fit.p_value | 已选表的增益下界和两方向单侧最坏尾概率。关闭时下界为 0。fit.by_direction 为经过相应接口计算的两个候选分数，不能直接当成已开启模型的结果 |

若有多张互相独立的问题表，计数及 b、z 形状为 [...,2,2]，幅度与尾概率为 [...,2]，传给 predict 的硬概念为 [N,...]。逐张表各有自己的错误水平。跨表筛选须另设多重比较方案。训练一对可微幅度的最简例子如下。

~~~python
raw = torch.nn.Parameter(torch.full((2,), -2.0, device=b.device,
                                    dtype=torch.float64))
opt = torch.optim.Adam([raw], lr=0.03)
for _ in range(100):
    opt.zero_grad()
    fractions = 0.95 * raw.sigmoid()
    loss = -policy(b, fractions).sum()
    loss.backward()
    opt.step()
trained = policy.decide(b, 0.95 * raw.detach().sigmoid())
~~~

上例训练两个方向各自的幅度，最终按单侧证据选择。只有两个标量时推荐 fit 的直接求解。若希望训练信息坐标和候选表再投影，请运行 python -X utf8 -B -m examples.directional。它从交互为零开始训练，并核验最终表与方向反转。project、decide 与解析 fit 在无梯度模式下运行。端到端梯度请走 policy 的前向损失或 FiniteAtomHead.objective。部署只保存 fit.risk、开关、概念规则与版本信息即可。不要让测试标签参与任何步骤。

**成立条件。** 分组和终点提前固定，给定格子后潜在完整标签独立，同格事件概率相同，输入频率使用拟合表对应权重。允许依赖结局的失访。保证针对给定输入分布的期望对数分数。它不包括患者个体的疗效、任意输入迁移、在同一批人上搜分箱、使用未知在险分母，或把多个不同时间点的独立预测硬拼成生存曲线。见[联合声明与投影证明](study/POOLED.md)。

### 如果研究问题是所有可能的加法对手

~~~python
from task6_surv import CompletionGame
game = CompletionGame(e, c, u)
free = game.solve()
print(free.lower_nats, free.upper_nats, free.gap)
print(game.lower(free.risk), game.upper(free.weights))
print(free.select(b))
fixed = game.fit_margin(b)
print(fixed.enabled, fixed.deployed_gain)
~~~

game(logits).mean() 是可微的最坏超额损失。每一种补全使用各自最优加法 logit 对手，loss 为负才表示当前表在所有补全上优胜。对最优求解，lower_nats 大于 0 支持启用，upper_nats 小于 0 排除统一改进，其余情况不能判定。上下界是两种数值证据，不是两个置信限。求解器未充分收敛时必须保留 gap，不可只看标志。每张表以浮点双精度计分，上下端各留 $10^{-11}$ nat 的计算余量，不作机器舍入的形式证明。solve 需要 SciPy 并在 CPU 上求解，梯度计算与固定基线解析训练可在 PyTorch 设备上完成。

game.fit_margin(b) 与 game.fixed_gain(b,h) 比较一张指定基线，后者可反传。前者默认还要求所有相容表的交互方向与预测变化一致。默认 CompletionGame 描述经验缺失盒。用 CompletionGame(e,c,u,alpha=0.05) 生成更保守的逐表置信盒。分格保护与合并方向保护的假设和功效不同。见[固定对手](study/FIXED.md)、[统一预测](study/DIRECTION.md)和 python -X utf8 -B -m examples.fixed_margin。

## 七　两个模态都有多个状态时

[完整例子](examples/graph_head.py)可直接运行。下面设 counts 是训练折固定的 [T,K,L,2] 计数，末轴顺序为无事件、事件。T 是二元任务或离散时间段数量。示例用单个终点，几个支持格的真实主效应和修正都不需要提供。

~~~python
import torch
from task6_surv import SupportAtomHead

counts = torch.tensor([[
    [[3,17], [17,3], [10,10]],
    [[10,10], [3,17], [17,3]],
    [[17,3], [10,10], [3,17]]
]])
reference = SupportAtomHead.from_counts(counts, pseudo=0.5)
target = reference.target()
model = SupportAtomHead(counts.sum(-1))
opt = torch.optim.Adam(model.parameters(), lr=0.06)
for _ in range(120):
    opt.zero_grad(set_to_none=True)
    obj = model.objective(target)
    obj.loss.backward()
    opt.step()

grid = model.table()
print(model.dimension, grid.bits, grid.root.square().sum(-1))
x = torch.tensor([[0],[1]])
z = torch.tensor([[0],[2]])
pred = model(x, z)
assert torch.equal(model(x, z, enabled=False)[0], pred[2])
~~~

一个 3×3 完全表有 4 个独立交互方向。输出 grid.bits 每行顺序为共有、第一侧独有、第二侧独有、加性可用的协同、非加性交互，单位 bit。grid.root 每行 4 个方向坐标，平方和对应最后一项。grid.common_logit 包含截距和确定性共同分量效应，grid.x_logit 与 grid.z_logit 为单侧中心化效应。三者相加并取 sigmoid 得到 grid.additive。它们的数值和前三项信息量有不同含义。[数学条件](study/GRAPH.md)

* 由训练频数直接反求时，使用 reference 本身即可。其饱和解同时满足平滑交叉熵、加性辅助监督和五项对齐。普通梯度训练适用于联合损失、额外结构或外部编码器。示例没有证明五项对齐普遍胜过交叉熵。
* 训练暴露质量由 counts.sum(-1) 决定。pseudo 只平滑支持格的二元比例，不改变暴露权重。时间段共享同一个支持图，允许各期权重不同。各期缺格不一致时每期单独建一个头。暴露全零的区间没有可估计的目标。
* model.lookup[x,z] 给出行优先的支持边序号。负值表示无支持。须用 fallback 传入与新样本匹配的 [N,T] 外部概率，或在该输入上停止预测。零样本不等于真实结构零。不能用测试数据填补训练缺格。模型、基和支持在部署时必须固定。
* 两个编码器各自返回 [N,T,K] 与 [N,T,L] 类别概率时用 model.forward_soft(x_prob,z_prob,fallback=external_hazards)。梯度可经过状态混合到达两个编码器。它按每人两侧概率的乘积取平均。若稀疏图外仍有概率，就需要显式 fallback。没有给出一致的联合状态模型时不能把这个乘积假设解释成真实配对结构。
* 单独的 model.objective(target) 训练表参数。让神经编码器学习还要把 model.forward_soft 的预测接进患者级损失。训练更新编码器后，原参考表与新编码的群体分布或许不同。实际单侧保留性要在未参与拟合的数据上另查。

## 八　有未知标签时，按问题选择接口

~~~python
from task6_surv import (
    interaction_floor, interval_additive_loss, fit_cycle_policy, cycle_threshold,
    calibrate_binary_counts, calibrate_path_weight,
)
mass = counts.sum(-1)[0]
trained = reference.requires_grad_(False).table()
base = trained.additive.reshape(3, 3)
candidate = trained.hazards.reshape(3, 3)
lo = 0.65 * candidate
hi = lo + 0.35
floor = interaction_floor(mass, lo, hi)
policy = fit_cycle_policy(mass, base, lo, hi)
limit = cycle_threshold(mass, base, candidate)
print(floor.lower_bits, floor.upper_bits)
print(policy.lower, policy.upper, policy.gap, limit.fraction)
~~~

上例用 35% 假想失访作为压力设计。若手头直接有已知事件人数 e、已知未发生人数 c 和未知人数 u，则令 mass=e+c+u，在非空格取 lo=e/mass、hi=(e+u)/mass，空格填 0 和 1。训练时的经验比例只界定输入盒，不能当成真实率的置信限。上面两种构造不可混称。

| 研究问题 | 返回什么 | 不能推出什么 |
|---|---|---|
| 盒内每个完整真值是否都要求非加性交互 | interaction_floor 的最小必要性交互上下界，单位 bit。可用 interval_additive_loss(row, column, mass, lo, hi) 最小化加性上界 | flow 是从未知真值向增熵方向移动的质量，不能直接部署。上界大也不能证明必要 |
| 哪些格子可以共同改变并保持行列平均风险 | fit_cycle_policy 的 hazards、见证环及目标上下界，单位 nat。cycle_threshold 给出在指定完整率与均匀缺失压力下的临界比例 | 获益针对给定基线，不包括所有其他加性模型，也不保证换分布后的效果 |
| 这套已拟合方向能开多大 | 在独立校准患者上，由 calibrate_binary_counts 或 calibrate_path_weight 给出可选范围及采用的幅度 | 输入患者不能参与候选的训练，也不能让校准标签反馈后继续继承同一保证 |

对**一个二元终点**，给定独立校准计数 cal_events、cal_controls、cal_unknown，形状都是 [K,L]，使用真实整数人数。二元累计终点所有患者均有格子。对多期危险率，删失后的在险分母可能未知，不可把这种单期计数组装成多段结论。

~~~python
cal = calibrate_binary_counts(
    base, policy.hazards, cal_events, cal_controls, cal_unknown,
    centering="common", alpha=0.05,
)
reference.set_hazards_(cal.hazards[reference.lookup >= 0][None])
~~~

上例的 base 和 candidate 来自支持完整的一期表。稀疏情况先按 lookup 把支持边散入 [K,L]，无支持格由同一套外部概率填充。cal.hazards 是部署候选。set_hazards_ 会检验是否仍保持该头的固定边际。原主表相同时，set_root_ 可以装回相同基下的交互向量，超出可行幅度会报错。

对**整条生存路径**，用两个冻结模型在独立校准者上的入组预测得到 b_cal、h_cal，均为 [N,T]。edges 为从 0 开始的 [T+1] 递增边界。event=1 表示观察到事件，0 表示右删失。time 与 event 是每位患者一条记录。

~~~python
choice = calibrate_path_weight(
    b_cal, h_cal, time, event, edges,
    centering="common", min_gain_per_weight=0.0, alpha=0.05,
)
new_hazards = choice.mix(b_new, h_new)
~~~

校准时只允许事前选定一种 centering。individual 使用患者各自的下界，common 使用所有患者共用的下界。对固定比较与同一校准输入分布，在[证明](study/CALIBRATION.md)的独立性条件下，正幅度范围内的平均真实增益大于预设的每单位阈值乘以幅度。默认只检验符号。多组候选各跑一次不自动控制共同错误率。选择结果不允许使用相同校准标签重训后继续沿用。多期混合在完整路径概率上进行，通常不再维持各期条件危险率的原有边际。另见[局部方向证明](study/CYCLES.md)与[必要性证明](study/FLOOR.md)。

## 九　保存、恢复与验收

~~~python
torch.save(gate.state_dict(), "gate.pt")
restored = GuardedOverlay(T).to(device)
restored.load_state_dict(torch.load("gate.pt", map_location=device, weights_only=True))
restored.eval()
~~~

只加载可信来源权重。保持本模块 float64，把它与混合精度主干分开调用。保存时另存训练折标识的摘要、端点、时间单位、标签定义、切点规则、概念方向、预处理和外部基线版本。模块状态仅含聚合参数和选择标志。患者行与回调不进入 state_dict。小样本汇总仍需遵守原数据的使用范围。

验收时同时查关闭时与基线逐元素一致、单人和批量推理一致、反向梯度有效、新患者输入不包含结局、修正训练时基线为折外预测。若预测异常，先核对危险率含义、格序、期数、删失和设备。预留评价集只用于最终检验，不作修正或调参。

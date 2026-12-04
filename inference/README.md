# 从吃子方的下一手棋推测暗吃身份

在 1,256 局已有开发棋谱里，提取官方 AB-JChess 第一次暗吃后、它下一次行棋的公开选择。有 1,073 个去重样本，涉及 475 份底牌。完全按底牌拆分：820 个样本用于拟合，另外 253 个样本来自 112 份底牌，专用于样本外指标。输入文件的 SHA-256 及截至提取时的字节数已冻结，可在开发日志继续追加后重建。见 [数据清单](dataset.json) 与 [观测记录](events.jsonl)。

## 样本外预测结果

| 方法 | 自然对数损失 | 身份首选命中率 |
|---|---:|---:|
| 当时的棋池边际 | 1.46866 | 40.71% |
| 棋池加对手着法似然 | 1.46354 | 39.92% |
| 棋池加不看实走着的估值对照 | 1.47262 | 40.71% |

每个样本平均改善 0.00512 纳特，按整份发牌重采样的 95% 区间为 −0.00730 到 0.01707。对数损失的小幅改善尚无统计把握。这里测量的是对暗子身份概率的校准；实战胜率须另测。[拟合系数和详细指标](result.json)

## 反事实与对局

预测器只读取到决策点为止两边都能看到的走法和公开揭子。枚举自己的暗子被吃时可能的身份，然后重建各个假设下吃子方能够看到的棋史。每种可能身份分别搜索最佳应对及吃子方的实走着，拟合“确实选择了这个走法”的相对似然。棋谱中的被吃身份只用于监督。验证了 916 次可上线的输入投影；另有 178 局在实走着上发生第二次暗吃，此时上线的单枚丢失棋子模型停止工作。[协议](protocol.md) · [特征核验](verification.json) · [反事实搜索记录](counterfactuals.jsonl)

被吃身份为第 i 类的后验概率为 `q_i ∝ n_i × L_i`，其中 `n_i` 是当前可见棋池计数，`L_i` 是从该走法估出的似然。自己的存活暗子预期数量变成 `n_i − q_i`。候选用这个数量作为根节点己方暗子走法的揭子权重。在线分析与实战使用同一个单线程引擎和哈希表。开始分析时清空搜索表，有限节点的反事实搜索附加 4 毫秒时限，每手最多拿本来时限的 48% 来探测，多手累积未完成的身份估计。主搜索时限扣减已花费的墙钟时间。共享主机的调度延迟仍可能导致应答超过目标时限，单次诊断有过 78 毫秒的实测。[UCI 诊断](probe.json)

在已准备好仓库指定的官方 AB-JChess 引擎和权重后可重建，需 Python 3.11+、NumPy、SciPy、g++ 和支持 AVX-512 ICL 的 Linux 机器。补丁基于 AB-JChess 固定版本 `26ed809bed760f112455f17126983ed5bf1e51bc`，沿用引擎 GPL-3.0 或更新版本许可。

~~~sh
python3 inference/extract.py
python3 inference/evaluate_moves.py
python3 inference/fit.py
python3 inference/verify.py
ABJ_SOURCE=/path/to/AB-JChess bash inference/build.sh
python3 inference/smoke.py
python3 arena/match.py --candidate inference/engine \
  --baseline .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --movetime 50 --hash 16 --pairs 12 --seed 795013 --out inference/dev-50
~~~

# 按盖子数学习安静着排序

本候选使用 Maskfish 搜索、官方 AB-JChess 20261127 的 NNUE，以及从公开棋面学习的安静着排序。查表按棋子种类、起点、终点、位移和棋盘上剩余盖子数为候选着法评分。盖子数分为 0、1 至 6、7 至 16、17 至 30 四档。棋盘左右翻转、双方交换颜色共用参数。第一版和第二版在 8,192 节点和 65,536 节点的两次开发比较中排名相反，两档使用了不同的发牌。基于这个结果，本次保留阶段特征，缩减每步排序的计算量，再加入深搜对手实际选择的走法。[原版对照和预算](../README.md) · [搜索时的打分函数](phase_policy.h)

## 训练和留出

全部 5,448 个参数联合拟合。以第一版的 2,248 个定点权重为起点，新增 3,200 个按阶段调整的起点和终点参数。每个候选着用 7 个参数的和计分。训练目标为合法非吃子候选的条件负对数似然，加上相对初值的 L2 惩罚。输出精度为 1/256。搜索运行时沿用第一版的 PolicyWeight=2048，再叠加搜索自身记录的历史分。[完整权重](weights.json) · [训练脚本](fit.py)

公开专家棋谱提供 136,102 个拟合决策，占损失的 70%。另从已有的 128 局 65,536 节点开发赛中，只提取官方 AB 对手选择的非吃子着，占 30%。两组对手的同一发牌、同一局面及所选走法重复出现时保留一次。仅处理当前决策以前已公开的走子和揭子结果。使用独立裁判与引擎核对每个样本的完整合法安静着集合。32 副深搜牌按发牌散列固定划出 24 副拟合、8 副留出，得到 2,810 和 1,037 个决定。[所有新增训练输入](deep-choices.bin.zst) · [原始对局一](../depth-study/v1/games.jsonl) · [原始对局二](../depth-study/v2/games.jsonl) · [外部训练输入](../choices/manifest.json)

| 留出来源 | 发牌 | 决策 | 第一版／本版平均负对数似然 | 第一版／本版首选命中率 |
|---|---:|---:|---:|---:|
| 公开专家棋谱 | 252 | 26,673 | 2.9102／2.8539 | 14.89%／17.24% |
| 官方 65,536 节点搜索 | 8 | 1,037 | 2.9569／2.8893 | 13.89%／16.88% |

指标对决策等权，首选并列算命中。用同一原始输入重新拟合，所得权重与首份文件逐字节相同。搜索版在两方、八种棋子、全部起点终点和七个盖子边界值上的 907,200 项打分，均与训练表达式相同。[样本划分、输入指纹及拟合统计](fit.json) · [重训核对](retrain-check.log) · [运行时核对](verify.log)

## 开发赛

候选与官方 AB-JChess 均使用同一份官方 NNUE，每步发送 `go nodes 32768`，双方各一搜索线程、16 MiB 哈希。赛前登记 32 副新牌，每副交换红黑，总计 64 局。只有实际胜局占全部对局比例严格超过 55% 且通过重放，才可送入独立验证。与预登记时已汇总的 5,296 副牌无交集。[赛前计划和各组件指纹](dev-32768/design.json)

本版 30 胜、3 和、31 负，实际胜率 46.875%，按发牌配对的 95% 区间为 34.375% 至 59.375%。执红 14 胜、2 和、16 负，执黑 16 胜、1 和、15 负。5,168 个半回合全部通过重放，技术异常为零。按预设门槛本次止于开发赛。[逐手棋谱](dev-32768/games.jsonl) · [配对统计](dev-32768/paired.json) · [重放记录](dev-32768/replay.log)

候选与官方对手的落子响应时间中位数分别为 29.71 和 28.10 毫秒，两者最后一条 UCI 搜索报告的深度中位数均为 11 层，节点中位数分别为 33,391 和 24,600。引擎按各自的频率输出搜索进度，最后报告的节点数可能与总消耗有差异。[完整节点、深度和时间分布](dev-32768/timing.json)

## 运行和复查

从仓库根目录执行。以下命令复原本次比赛使用的 Linux x86-64 候选、准备官方对手与裁判，并重放已发布棋谱。

```sh
python3 opponent/prepare.py
bash arena/build.sh
mkdir -p .cache/phase-policy
xz -dc policy2/phase-policy/release/engine.xz > .cache/phase-policy/engine
chmod +x .cache/phase-policy/engine
(cd .cache/phase-policy && sha256sum -c ../../policy2/phase-policy/release/engine.sha256)
python3 arena/audit.py policy2/phase-policy/dev-32768
python3 research/summarize.py policy2/phase-policy/dev-32768
```

以下命令重训、只从完整源码包重建并与发布程序比较。打包构建使用本机 CPU 指令集，逐字节核对对应原始构建环境。对局命令把新的复现日志写到独立目录。引擎和裁判的指纹必须与预登记吻合。

```sh
python3 policy2/build.py tracer
OPENBLAS_NUM_THREADS=1 python3 policy2/phase-policy/fit.py
python3 policy2/phase-policy/verify.py
python3 policy2/phase-policy/develop.py run --out .cache/phase-policy/dev-reproduction
```

[可执行文件](release/engine.xz) · [GPL 对应源码](release/corresponding-source.tar.gz) · [发布文件指纹](release/SHA256SUMS)

# 揭棋安静着排序模型

这个模型学习强搜索在多个合法非吃子着中会选择哪一着，并为 Maskfish 的搜索树排序提供先验分。训练集取自 jqe 对四个引擎的 4,000 局长时限公开比赛。训练程序重放每盘棋的公开棋面，在专家选择非吃子着时通过独立裁判枚举同局面的合法非吃子候选。着法的训练特征只包括走子类别（盖子同属一类）、相对起点与终点、横纵位移和向中路靠近的程度。红黑和左右镜像共用参数。对局中的真实暗子身份仅在该子走动公开后进入棋面。

模型为 L2 正则化的条件逻辑回归，`order.json` 保存全部 2,248 个定点参数。训练与验证按发牌种子分组，与上一层静态网络的拆分一致。46,611 个局面用于训练，9,984 个验证局面共含 349,864 个合法候选。在这些验证局面上，专家着的平均负对数概率为 2.907，均匀分配概率时为 3.413。并列最高分也计入时，第一选择命中率为 17.62%。[语料](https://github.com/devinokeefe/jieqi/tree/331a6e612a038c4a04cf980f7b9482910fd50078/results/formal)

推理时将参数预展开成按棋子、起点和终点索引的小表，只调整普通非吃子着的排序。置换表着和杀手着仍优先搜索，裁判、信息可见范围和合法着不变。UCI 参数 `PolicyWeight` 默认为 2048，设为 0 可以关闭先验，用于消融实验。本版本基于 2026-12-03 发布的 Maskfish 源码提交 `7b5fc71`，沿用其搜索参数，采用 GPL-3.0-or-later。[上游源码](https://github.com/nguyenhungitc/maskfish/tree/7b5fc71b8faa4a719245b220faf91e39060a8f44)

## 构建及运行

在有 Git、G++（支持 C++20）和 Python 3 的 Linux x86-64 主机上运行以下命令。`build.py` 获取固定上游源码并构建本机 CPU 版本。已有对应 Git 仓库时，可加上 `--source /path/to/maskfish` 离线构建。程序从 UCI 的 `EvalFile` 载入神经网络。

```sh
python3 opponent/prepare.py
python3 model/policy/build.py --out .cache/quiet-policy/engine
.cache/quiet-policy/engine
```

在 UCI 中依次发送以下命令，把网络路径换成上一步生成的绝对路径。

```text
uci
setoption name EvalFile value /path/to/.cache/AB-JChess-20261127/abjchess-20261127.nnue
isready
position startpos
go nodes 8192
```

## 复现实验

从仓库根目录执行。重训需要 NumPy、SciPy，以及源码固定版本 `331a6e612a038c4a04cf980f7b9482910fd50078` 的 jqe 公开数据。

```sh
bash arena/build.sh
OPENBLAS_NUM_THREADS=1 python3 model/policy/train.py --games /path/to/jqe/results/formal --out model/policy/order.json
```

一次 16 组换色的开发赛以每着 8,192 节点、单线程、16 MiB 哈希表，对阵官方 AB-JChess 20261127，获 18 胜 2 和 12 负（胜场占比 56.25%）。评测对局逐步记录在 [开发赛目录](../diagnostics/quiet-policy-8k/)。这个小样本用于筛选候选模型。

冻结模型后的独立等节点验证使用 100 个新发牌、共 200 局。候选取得 **103 胜、6 和、91 负**，实际胜率 **51.5%**，换色配对重采样 95% 区间为 **44.5%–58.5%**。执红 54 胜，执黑 49 胜。200 局全部通过裁判重放，未达到 55% 目标。[完整独立对局与统计](../diagnostics/quiet-policy-secondary-8k/) · [验证参数](secondary-protocol.json)

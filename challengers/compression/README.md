# 揭棋网络通道压缩

`student.py` 读取 20261127 原始 768 维 HNN，成对选取乘积激活的通道，保留棋子编码、将帅位置桶、16 组 PSQT 以及后续整数量化层。复原 768 维全部通道时，输出与原权重的 SHA-256 完全相同。384 维学生对应原变换器的 192 对通道。

`select` 在提供样本激活时，按每个局面桶中隐藏通道激活的方差和原头部的归一化权重能量选择通道。保留威胁特征时固定前 128 对，以兼容上游 JQT1 表。只有先验权重时保存为 `prior-*.json`。蒸馏后的配置可在同一 JSON 中提供量化后的 `heads[16][16][width]`、`bias[16][16]`，然后用同一工具复原完整网络。

下列命令可以在现有工作区生成先验基线，或从冻结配置重建学生。Python 依赖为 NumPy，原始模型由 `opponent/prepare.py` 提供。

```sh
python3 challengers/compression/student.py .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  challengers/compression/prior-384-full.json .cache/dualsearch/prior-384-full.hnn
ROUTING=1 bash challengers/dualsearch/build.sh
```

`ROUTING=1` 构建能为棋子编码相同的主网和学生共享特征增量的搜索引擎。搜索中设置 `ChanceProbeSmall=1` 开启辅助估值。`AuxProtectPly` 指定主变化起始几层使用完整主网，`AuxMaxPct` 指定可改用辅助网的暗子身份概率上限。每个引擎仍只用一线程搜索。上游代码按 GPL-3.0 发布。[模型来源](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc)

`greedy.py` 用训练局面的分桶协方差和教师首层激活，成对保留同一通道在双方视角下的贡献。两种 384 维学生分别保留所有 128 对威胁通道，或只选择完全独立于威胁表的通道。随后 `model/distill/fit.py` 重新拟合 16 个材料桶的量化首层，并用输出误差修正直连通道。下列命令可从拟合后的配置重建学生。保留威胁表的学生应得到 SHA-256 `4aa17cf16c3cf0c1a627c760697fd96b5f2df81654b1aee6bbb647138c40fb30`，独立通道学生应得到 `3d0fc45f9015a6b6f3dab0d9bac6c90a9883f646565e0547bdf8b91d6822bc6d`。

```sh
python3 challengers/compression/student.py .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  model/distill/student-384-full.json .cache/dualsearch/student-384-full.nnue
python3 challengers/compression/student.py .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  model/distill/student-384-independent.json .cache/dualsearch/student-384-independent.nnue
ANCHORED=1 bash challengers/dualsearch/build.sh
```

`ANCHORED=1` 还支持对每种暗子揭晓结果做局面校正。首先由学生搜索该结果的子树，再把教师与学生对该结果的静态评价差值裁剪至 ±600，按 `AuxAnchor` 的百分比加入浅搜结果。`AuxAnchorPly` 限定支付这次校正开销的最大深度。本轮开发对局使用每步 50 毫秒、16 MiB 哈希、单线程、同一暗子布局换色。24 局原始消融学生共 12 胜 2 和 10 负，逐局棋谱和独立裁判复核位于 `experiments/dev-dualanchor-ablate-50/`。

保留威胁特征的蒸馏学生固定使用 75% 局面校正，最多校正至根下第 6 层。第一组 12 对布局中取得 15 胜 2 和 7 负。冻结模型、参数和时限后，在第二组独立的 32 对布局中取得 27 胜 1 和 36 负，实际胜率 42.19%，按成对布局自助抽样的 95% 区间为 32.81%–51.56%。这次复测没有重现小样本中的胜率。两组实验的逐步记录分别保存在 `experiments/dev-distilled-full-anchor-50/` 与 `experiments/dev-distilled-guard-50/`。

`QGATE=1` 在静态搜索的零窗口叶子增加可选的学生快速判断。如果学生得分扣除 `AuxQMargin` 后仍超过当前下界所需的 beta 阈值，引擎可以跳过该处的教师评价。原窗口、未被将军、缓存中没有可用静态分数等条件由搜索代码校验。`calibrate.py` 只取训练集计算学生相对教师的单侧误差分位数。384 维威胁投影学生的 90% 分位数是 191 分。使用该裕量和 75% 揭晓校正的 20 对新布局得到 15 胜 2 和 23 负，胜率 37.50%，记录见 `experiments/dev-distilled-qgate-50/`。

`PROFILED=1` 用同一批开发局面进行双网络引擎的编译器性能采样，以 `PROFILE_STUDENT` 指定参与采样的学生。原始教师始终由 `PROFILE_TEACHER` 指定。设置 `LAZY_BITBOARDS=1` 可延迟主网的威胁特征生成，设置 `QUIET_POLICY=1` 可复用项目已经训练的安静着法排序模型。冻结后的权重、搜索设置和每步结果可从各实验目录复查。

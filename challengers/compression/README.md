# 揭棋网络通道压缩

## 768 通道长时限专家模型

`expert-head-768.nnue` 直接兼容官方 AB-JChess 20261127。训练使用公开长时限比赛中的 95,005 个局面，用每局行棋方的搜索分与最终结果拟合原始网络的后两层。不同引擎和暗子阶段的打分先按训练集校准。按发牌分开后，训练集有 78,305 个局面，检验集有 16,700 个局面。网络的输入宽度、威胁特征、走法搜索、每个节点评估的运算量与原版一致。

在未参与训练的另一组 541 个局面上，官方十一月版以 262,144 节点预算重新搜索。以这些搜索分换算的预期得分为目标，原版与新模型的均方误差分别为 0.003354 和 0.003034。独立原生前向核在 8,000 个实际局面逐项复核了完整网络输入与最终整数分。8,192 节点同程序开发对局共 64 局，新模型 35 胜 0 和 29 负，胜率 54.69%，布局配对自助抽样的 95% 区间 43.75%–65.63%。冻结权重后，在另一批 24 对布局上按每步 50 毫秒复测，结果为 21 胜 2 和 25 负，胜率 43.75%，48 局均通过重放。[深搜评估](deep-transfer.json) · [节点对局](../../experiments/dev-expert-head-8192/) · [限时复测](../../experiments/dev-expert-head-50/)

从仓库根目录解压完整权重，或用原版网络和冻结的量化参数直接重建，两种方式应得到相同的 SHA-256 `2fb760664087469410840c54fdd6a29e79bfaa9fac787c751f09e2803fcdb0fc`。启动引擎后通过 UCI 选项 `EvalFile` 指向解压出的绝对路径。原始网络及引擎在 AB-JChess 项目按 GPLv3 许可提供。[官方发行版](https://github.com/lxsgx23/AB-JChess/releases/tag/AB-JChess-20261127) · [源代码、许可及作者说明](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc)

```sh
cat challengers/compression/weights/expert-head-768.nnue.xz.part1 challengers/compression/weights/expert-head-768.nnue.xz.part2 | xz -dc > expert-head-768.nnue
sha256sum expert-head-768.nnue
python3 challengers/compression/refit_head.py .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  challengers/compression/expert-head-768.json .cache/distilled/expert-head-768.nnue
```

## 压缩与双网络实验

在上述 768 通道模型基础上，进一步用 50,804 个棋面的专家选择训练着法排序。留出局面的专家着法首选命中率从 30.61% 升至 31.77%。[模型与原生验证](RANKING.md)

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

关闭揭晓子树的学生路由后，使用延迟威胁、安静着法排序和静态搜索 273 分裕量的组合，在 20 对新布局取得 20 胜 1 和 19 负。12 次断言版搜索分别覆盖 384 通道威胁网络及无威胁投影网络，逐节点评估检查了增量评价、揭晓校正和静态搜索分数与完全重算的一致性。记录在 `experiments/dev-distilled-lazy-quiet-50/` 与 `qgate-verification.log`。

## 单网络的威胁估计

`expectation.py` 生成可直接装入 AB-JChess 20261127 的 896 通道网络。教师原有的 768 个激活全部保留，红黑两个视角各增加 64 个根据棋子位置推断的威胁通道。每个材料桶学习一组系数，用实际威胁与位置推断之间的差异修正评价。原模型的其他层保持原有权重。两种模型均在 8,000 个含揭子与暗吃的实际局面上逐项验证了全部 896 个输入及最终整数估值，最大差值为 0。

| 模型配置 | 训练标签 | 预留局面概率均方误差（原模型 → 新模型） | 网络 SHA-256 |
| --- | --- | --- | --- |
| `expectation-896.json` | 官方十一月版每局面约 16,384 节点预算 | 0.0050602 → 0.0050152 | `2f642efbc1ec4d6b460c5a7c3bd148bfa9a5399da7569b0c80fdcd90e6ae4b28` |
| `expectation-896-expert.json` | 95,005 个公开长时限着法的搜索分和对局结果 | 0.0126952 → 0.0121019 | `41aa32fbdb79bb23a555acb4ae38705d5e4f19185abb86a26abf2a762425fb18` |

量化配置与训练得到的投影矩阵可以重建网络。开发对局双方均运行同一官方十一月版引擎，仅更换权重文件。8,192 节点的初步对局中，第一个模型取得 30 胜 3 和 31 负，完整棋谱见 `experiments/dev-expectation-8192/`。第二个模型在同条件的 64 局中取得 29 胜 2 和 33 负，记录见 `experiments/dev-expectation-expert-8192/`。单个局面的误差改善与实战胜率分别报告。

```sh
python3 challengers/compression/expectation.py .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  model/distill/ft-correction.npz challengers/compression/expectation-896-expert.json \
  .cache/distilled/expectation-896-expert.nnue
```

`mix_threats.py` 另行测试只调整全局威胁幅度的简化模型。6,616 个训练局面选择将真实威胁与位置估计的差异放大 25%。该方案在 1,384 个预留局面的概率均方误差由 0.0050602 升至 0.0051976。数据见 `mixed-threat-calibration.json`。

# 十一月版 AB-JChess 搜索蒸馏

这组模型以 AB-JChess 20261127 的 768 通道揭棋 NNUE 为教师。重放长时限公开对局后，从行棋者能看到的局面抽出 120,429 个样本，包含吃子、揭子和非吃子着之前的局面。按发牌种子分组，99,374 个训练样本用于通道选择和回归，21,055 个样本用于检验静态评估。语料的六组比赛均来自 jqe 发布的公开记录。[固定语料版本](https://github.com/devinokeefe/jieqi/tree/331a6e612a038c4a04cf980f7b9482910fd50078/results/formal)

原版十一月引擎进一步搜索了其中随机抽取的 8,000 个局面，每局面一个线程、16 MiB 哈希表、16,384 个搜索节点预算。标签记录包括 FEN、建议着法、分数类型、最后一次迭代报告的节点数和深度。中位报告深度为 10，中位报告节点数为 13,155.5。模型使用 7,406 条普通分值记录中的训练子集微调，对 594 条杀棋分值保留原始记录。[教师记录](labels/teacher.jsonl) · [参数与文件指纹](labels/manifest.json)

## 运行深浅搜索差值模型

在 Linux x86-64 上从仓库根目录运行。还原这个模型只需要 Python 3 标准库。第一条命令下载并校验十一月版官方程序及基底网络。引擎启动后通过标准 UCI 接收局面和搜索指令。

```sh
python3 opponent/prepare.py
base=.cache/AB-JChess-20261127/abjchess-20261127.nnue
python3 model/distill/restore.py "$base" model/distill/student-768-depth.json .cache/distilled/student-768-depth.nnue
.cache/AB-JChess-20261127/abjchess-android-x86_64
```

以下为引擎启动后输入的一个例子，模型路径相对于启动目录。

```text
uci
setoption name EvalFile value .cache/distilled/student-768-depth.nnue
isready
position startpos
go movetime 50
```

## 网络与验证

每个输入通道由两个整数累加器通道相乘得到，红黑双方各提供一份激活。压缩时把相关系数高、仍能解释新信息的一组通道留在变换层。随后对 16 个局面区间分别重新拟合第一层 16 个神经元的全部权重和偏置，量化后仍使用原生整数推理。样本过少的区间会借用其它训练局面，在该区间用原网络重算目标。512 和 768 通道版本还根据原版引擎的搜索结果微调评估层中直接通向输出的神经元。

实测评估器使用原生威胁特征和逐局面可见的暗子池。原始网络的独立前向计算在全部 120,429 个样本上逐点匹配引擎返回的整数评估。静态误差与实战胜率分别记录。[通道选择与打包源码](../../challengers/compression/)

| 模型配置文件 | 完整网络 SHA-256 | 验证集对原始静态分值的平均绝对差 |
|---|---|---:|
| student-128-projected.json | a6b202e08ff36e3373e1a1485325daa9fae50c5232925ab16953d3a359c333d5 | 189.26 cp |
| student-384-full.json | 4aa17cf16c3cf0c1a627c760697fd96b5f2df81654b1aee6bbb647138c40fb30 | 77.29 cp |
| student-384-projected.json | 39407e005265fef5ba471171e7fe87af1dc24c95f45a65ebfb0dc4885f0e9015 | 128.13 cp |
| student-384-independent.json | 3d0fc45f9015a6b6f3dab0d9bac6c90a9883f646565e0547bdf8b91d6822bc6d | 178.02 cp |
| student-512-search.json | 756b356f8fe0264129485cedb002f22700618197617abc050746a2ea7598e468 | 55.68 cp |
| student-768-search.json | dc849e7d2aaa5c46d3a9d27f9a7034cc6497b01c169977eccb67050bc76ce15b | 56.05 cp |

其中 768 通道网络对保留的十一月搜索标签的平均绝对差由 463.9 cp 降至 438.7 cp。512 通道网络从 468.8 cp 降至 456.8 cp。搜索标签包含战术局面，部分局面估值很大。

## 还原网络

从仓库根目录运行，使用 Python 3、NumPy 和 SciPy。以下命令以 512 通道模型为例，其他版本替换 JSON 文件名即可。

```sh
python3 opponent/prepare.py
mkdir -p .cache/distilled
python3 model/distill/restore.py \
  .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  model/distill/student-512-search.json .cache/distilled/student-512-search.nnue
```

## 重训

使用 GCC 的 C++20 支持、NumPy、SciPy、固定的 jqe 和 Maskfish Git 源码。以下命令从公开对局产生 512 通道模型。

```sh
export OPENBLAS_NUM_THREADS=1
base=.cache/AB-JChess-20261127/abjchess-20261127.nnue
engine=.cache/AB-JChess-20261127/abjchess-android-x86_64
work=.cache/distill-work
mkdir -p "$work"
bash model/distill/build.sh /path/to/maskfish "$work/extractor"
python3 model/distill/dataset.py --games /path/to/jqe/results/formal --base "$base" \
  --extractor "$work/extractor" --out "$work"
python3 model/distill/label.py --data "$work" --engine "$engine" --net "$base" --out "$work/labels"
python3 challengers/compression/greedy.py "$work/full.npz" "$work/selected.json" --width 512 --threats
python3 model/distill/fit.py --data "$work/full.npz" --net "$base" --profile "$work/selected.json" \
  --labels "$work/labels/teacher.jsonl" --label-mix 0.20 \
  --out "$work/student.json" --net-out "$work/student.nnue"
```

384 通道静态版本分别选 `--width 384 --threats` 和 `--width 384 --independent`，拟合时省略 `--labels`。768 通道使用已存的 `selected-768.json` 与 `--label-mix 0.45`。特征提取器对应 Maskfish 源码提交 `7b5fc71b8faa4a719245b220faf91e39060a8f44`。[Maskfish 源码](https://github.com/nguyenhungitc/maskfish/tree/7b5fc71b8faa4a719245b220faf91e39060a8f44)


## 可增量更新的威胁特征

`student-384-projected` 在常规棋子位置编码中吸收原网络的部分威胁信息。训练时对同一观察者局面分别运行带威胁表和省略威胁表的完整原网络，计算 128 个受影响累加器通道的差值，再用盘上各子的增量贡献拟合这些差值。约 460 KiB的压缩参数保存在 [ft-correction.npz](ft-correction.npz)。推理只需要更新棋子位置和可见暗子池。还原后的网络为 7,332,584 字节，原生引擎独立加载还原文件后，全部 21,055 个留出局面的平均绝对误差为 128.128 cp。[原生验证](native-validation.json)

在开发集上，以官方网络作为主网络，将该网络用于揭子分支并对六层内的深搜索结果施加 75% 的校准。相同步时每步 50 毫秒，12 组换色发牌获得 13 胜、1 和、10 负，胜率 54.17%。同批中保留完整威胁表的 384 通道版本为 15 胜、2 和、7 负，在另外 32 对开发发牌上为 27 胜、1 和、36 负。512 与 768 通道搜索修正版本分别作为主网络进行了 24 局开发赛，各取得 8 胜及 10 胜。[投影版棋谱](../diagnostics/projected-anchor-50/) · [带威胁表版棋谱](../../experiments/dev-distilled-guard-50/) · [512 通道](../diagnostics/search-student-512-50/) · [768 通道](../diagnostics/search-student-768-50/)

基于上述 `work` 工作目录重训投影网络如下。

```sh
python3 model/distill/project_threats.py --extractor "$work/extractor" --data "$work" \
  --base "$base" --delta "$work/ft-correction.npz"
python3 model/distill/select_projected.py "$work" "$work/selected-384.json" --width 384
python3 model/distill/fit.py --data "$work/full.npz" --net "$base" \
  --profile "$work/selected-384.json" --activation "$work/corrected.npy" \
  --ft-delta "$work/ft-correction.npz" --out "$work/student.json" --net-out "$work/student.nnue"
python3 model/distill/validate_native.py --extractor "$work/extractor" --data "$work" \
  --profile "$work/student.json" --net "$work/student.nnue" --out "$work/native-validation.json"
```

## 安静局面评估

`quiet.py` 用独立裁判剔除正在被将军或教师最佳着为吃子的局面。对于无吃子的揭子着，评分仍包含揭子的不确定性。保留两个观察方向激活的差值，使新加的评估项在红黑观察方向交换时变号。每个局面区间从共享岭回归解学习修正，并将其量化写入原网络第一层直达输出的神经元，推理开销与原网络相同。

最初的 16,384 节点标签版本在 20,494 个训练局面拟合，对 649 个保留的十一月搜索标签产生 117.76 cp 的平均绝对差，原网络为 118.67 cp；按 400 cp 尺度计算的胜分均方差由 0.00369 变为 0.00379。双方均使用官方发布二进制、各自加载指定网络的 50 毫秒开发赛结果为 9 胜、0 和、15 负。[模型权重与训练统计](student-768-quiet.json) · [开发棋谱](../diagnostics/quiet-value-50/)

```sh
bash arena/build.sh
python3 model/distill/quiet.py --data "$work" --games /path/to/jqe/results/formal \
  --base "$base" --labels "$work/labels/teacher.jsonl" \
  --out "$work/quiet.json" --net-out "$work/quiet.nnue"
```

使用相同训练集和投影方法生成的 128 通道版本占 2,827,496 字节。通道选择步骤用 `--width 128`，之后仍用该版本选出的通道重训评估头。原生引擎独立读取该版本，在全部 21,055 个验证局面复核了误差。[原生验证](native-128-validation.json)

128 通道投影辅助网络在相同的 12 对开发发牌上获得 12 胜、1 和、11 负，全部 24 局通过独立裁判重放。[完整对局](../diagnostics/tiny-anchor-50/)

## 十六倍搜索节点的训练标签

原版 AB-JChess 在 3,200 个完全相同的观察者局面上，将每局面预算从 16,384 个节点提高至 262,144 个节点。最后完整迭代的中位深度从 10 提高到 15，中位报告节点数从 13,277 提高到 198,229。最佳着有 964 个发生变化。2,907 条结果为普通估值，其余 293 条为杀棋分。两次均得到普通估值的局面，其估值改变量绝对值的中位数为 55 cp。[完整深搜索标签](deep-labels/teacher.jsonl) · [两个搜索预算的比较](deep-labels/comparison.json)

`student-768-depth` 从深搜索与浅搜索的成对差值训练 NNUE 输出层。它在 16 个局面区间按区间原有的 32 个隐藏单元学习权重，保留整数推理。1,851 个发牌分组训练样本与 393 个留出普通分值样本用于这次拟合和评分。在留出样本上，将估计的修正量加到浅搜索分后，对深搜索分的平均绝对差由 78.87 降至 77.26 cp。按 430 cp 尺度计算的期望分均方差则由 0.001046 变为 0.001055。原生评估在全部 21,055 个留出局面上验证，导出文件为 25,804,928 字节，SHA-256 为 `3087897218e1b3668b95ae6b23ca8c386b8b3a22fc754addeee6699b6693f3d3`。[完整增量](student-768-depth.json) · [原生分值验证](native-depth-validation.json)

`student-768-quiet-deep` 把对应的 3,200 条短搜索标签升级至深搜索版本，保留长时限公开棋谱辅助训练。20,383 个安静局面用于拟合。在 632 个留出的 AB 普通分值样本上，静态分数的平均绝对差由 126.90 降为 124.36 cp，期望分均方差由 0.004224 变为 0.004281。导出模型 SHA-256 为 `d90bdd610bc249bd596730adfd4bb223ad414cbe2727d678cf45565a4fde3647`。[模型与指标](student-768-quiet-deep.json)

```sh
python3 model/distill/label.py --data "$work" --engine "$engine" --net "$base" \
  --out "$work/deep-labels" --nodes 262144 --count 3200
python3 model/distill/compare_horizons.py --short "$work/labels/teacher.jsonl" \
  --deep "$work/deep-labels/teacher.jsonl" --out "$work/deep-labels/comparison.json"
python3 model/distill/depth_gap.py --base "$base" --data "$work" \
  --short "$work/labels/teacher.jsonl" --deep "$work/deep-labels/teacher.jsonl" \
  --out "$work/depth.json" --net-out "$work/depth.nnue"
python3 model/distill/quiet.py --data "$work" --games research/data/jqe-formal \
  --base "$base" --labels "$work/labels/teacher.jsonl" --upgrade-labels "$work/deep-labels/teacher.jsonl" \
  --out "$work/quiet-deep.json" --net-out "$work/quiet-deep.nnue"
```

## 两组独立学习层的组合

将本文的 768 通道十一月搜索蒸馏第一层与 95,005 个长时限公开专家标签训练的后部神经层组合，原生推理的宽度和层数与原始网络一致。6,616 个训练样本按固定的五种比例比较是否需要削弱第一层的修正量。深搜索标签在选择过程中权重为短搜索的两倍。训练选择的比例为 1.0，随后在按原发牌分组隔离的 541 个深搜索样本上测得期望分均方误差为 0.002871，原网络为 0.003354，仅替换专家后部层时为 0.003034。此外，1,384 个含短搜索和深搜索的留出样本分别测得组合网络 0.005106、原网络 0.005293。完整原生网络的 SHA-256 为 `a79bfa0254dbf561fadfbc360b2b0541cecfe415a8c3366afa34fe795b2af493`。[参数与选取记录](student-768-composed.json) · [实际导出文件的独立原生评分](composition-native.json) · [公开专家标签来源](../../challengers/compression/expert-targets.json)

```sh
python3 model/distill/compose.py --base "$base" --data "$work" \
  --fc1 model/distill/student-768-search.json --tail challengers/compression/expert-head-768.json \
  --short "$work/labels/teacher.jsonl" --deep "$work/deep-labels/teacher.jsonl" \
  --out "$work/composed.json" --net-out "$work/composed.nnue"
```

两种 262,144 节点蒸馏模型的 12 对换色开发赛都以未改动的官方发布程序运行，双方仅有网络文件不同。深浅搜索差值模型获得 15 胜、0 和、9 负，升级安静局面模型获得 11 胜、0 和、13 负。两组均完成独立裁判重放。[差值模型短赛](../diagnostics/depth-50/) · [安静局面模型短赛](../diagnostics/quiet-deep-50/)

深浅搜索差值模型与组合模型在第二批开发赛之前均已冻结权重和 32 对新发牌。前者 64 局取得 **36 胜、1 和、27 负，胜率 56.25%**。按发牌成对重采样的 95% 区间为 45.31% 至 67.19%。执红 22 胜、10 负，执黑 14 胜、1 和、17 负。全部 64 局通过独立裁判重放。这个记录用于挑选进入正式验证的候选。[冻结记录](../diagnostics/depth-guard-50/design.json) · [对局与统计](../diagnostics/depth-guard-50/)

组合模型在同批预先固定的 32 对开发发牌中获 30 胜、1 和、33 负，胜率 46.875%，配对重采样 95% 区间为 34.38% 至 59.38%。64 局均通过独立裁判重放。[冻结记录](../diagnostics/composed-guard-50/design.json) · [对局与统计](../diagnostics/composed-guard-50/)

深浅差值网络随后在已冻结的 **100 对新发牌、200 局**独立验证中取得 **98 胜、3 和、99 负，胜率 49.0%**。按发牌成对重采样的 95% 区间为 43% 至 55%。候选执红 52 胜、1 和、47 负，执黑 46 胜、2 和、52 负。200 局全部通过重放，技术异常为零。[赛前冻结和独立验证全记录](../../experiments/holdout-depth-50)

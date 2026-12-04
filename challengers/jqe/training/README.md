# JQE 估值网络蒸馏

这里提供四份可直接由 JQE 的 UCI `EvalFile` 载入的 JQN 模型。训练采用 11 月 27 日版 AB-JChess 的搜索评价、公开长时限比赛的搜索评价，以及 512 组新发牌的自对弈。JQE 引擎和原始权重固定在 MIT 项目提交 `331a6e6`。[原版引擎及构建方法](../) · [训练数据指纹](data-manifest.json)

## 模型和对局

| 模型 | 原版 | 训练内容 | 50 毫秒开发赛胜／和／负 | 实际胜率 |
|---|---|---|---|---:|
| [it014-distilled.jqn](it014-distilled.jqn) | it014 | 仅拟合最后的输出层 | [16／1／15](it014-50/paired.json) | 50.00% |
| [xpl-distilled.jqn](xpl-distilled.jqn) | xpl-r5 | 拟合 16→32→1 的估值头 | [19／2／43](xpl-50/paired.json) | 29.69% |
| [it014-qat.jqn](it014-qat.jqn) | it014 | 联合拟合量化的 512→16 首层和估值头 | [21／2／41](qat-50/paired.json) | 32.81% |
| [it014-position.jqn](it014-position.jqn) | it014-qat | 重新拟合子力位置和暗子池计数 | 仅完成离线评估 | — |

每个引擎使用单线程和 16 MiB 哈希表。同一发牌交换先后手，对方使用官方 20261127 程序及原配网络。原版 it014 在与第一行相同的 16 组发牌上取得 12 胜 20 负。第二行及第三行使用各自独立的发牌。胜率按胜局除以总局数计算。每个赛程目录保存预设参数、引擎及模型指纹、逐手棋谱、计时和重放记录。[原版对照](../reference-50/)

## 对留出发牌的评估

同一发牌的两个颜色和不同走法始终在同一数据分组。预留一组训练内发牌选择层数、步数和收缩系数，再用剩余的预留发牌评估。表中为按行棋方的胜率估计计算的概率均方误差，越小越好。搜索分数通过 `1 / (1 + exp(-cp/430))` 换算。自对弈目标混合了 82% 搜索概率和 18% 实际结局得分。

| 目标 | 留出局面 | 原 it014 | it014 蒸馏 | it014 量化训练 | 原 xpl | xpl 蒸馏 |
|---|---:|---:|---:|---:|---:|---:|
| 官方 AB 每局面 262,144 搜索节点 | 541 | 0.007584 | 0.007303 | 0.006661 | 0.007043 | 0.006991 |
| 官方 AB 每局面 16,384 搜索节点 | 1,384 | 0.009511 | 0.009267 | 0.008781 | 0.009357 | 0.009182 |
| 公开长时限专家 | 16,700 | 0.014546 | 0.014215 | 0.014126 | 0.015446 | 0.014362 |
| 本项目自对弈 | 3,817 | 0.012791 | 0.012717 | 0.011948 | 0.012691 | 0.012837 |
| 官方 AB 原生静态评价 | 21,055 | 0.004369 | — | 0.004148 | — | — |

JQN 的 1,470 项输入经 256 通道特征变换后，按当前行棋方与对手的次序拼成 512 项。第一种方法从 JQE 原生评估读取 16 项首层输出及位置分，训练浮点估值头。第二种方法直接读取原生整数输入，每次前向计算都按 JQE 的逐行 int8 缩放和舍入重新量化首层。it014 量化模型由训练内发牌选择 450 次更新和 0.5 的收缩比例。四份模型均在 139,306 行 FEN 上经原生引擎复算，训练实现复算分数的最大差异为 1 cp。逐项指标和训练记录保存在各模型描述中。[it014](it014.json) · [xpl](xpl.json) · [it014 量化训练](it014-qat.json)

第四份模型在量化训练模型基础上拟合原生位置分。训练内选择 L2 正则 0.0006 和 0.5 的收缩比例。官方深搜、短搜、公开专家、静态评价的留出误差分别为 0.006514、0.008554、0.013984、0.004111，自对弈误差为 0.011971。该模型的四组误差略降，自对弈误差略升。位置和暗子池的原生特征全部归档，可从原始 FEN 逐字节重新生成。[校准系数与留出结果](it014-position.json) · [原生棋子和暗子池索引](data/psqt/manifest.json)

## 重建和再训练

下面的命令均从仓库根目录执行。重建完整 JQN 需要 Python、NumPy 和 SciPy。每次重建都会验证基准权重及产物的 SHA-256。

```sh
j=challengers/jqe
t=$j/training
w=.cache/jqe-training
python3 "$t/train.py" "$j/weights/it014.jqn" "$t/it014.json" "$w/it014-distilled.jqn"
python3 "$t/train.py" "$j/weights/xpl-r5.jqn" "$t/xpl.json" "$w/xpl-distilled.jqn"
python3 "$t/qat.py" "$j/weights/it014.jqn" "$t/it014-qat.json" "$w/it014-qat.jqn"
python3 "$t/position_fit.py" "$w/it014-qat.jqn" "$t/it014-position.json" "$w/it014-position.jqn"
```

| 模型 | SHA-256 |
|---|---|
| it014-distilled | `f70bfb03c073166fe826bce8494ad7282a49e64019d0e2df7a97d2baffe135a8` |
| xpl-distilled | `e7251c31a9d8ae9ca3ede6e663fbaa45c4cc0f84c3a2f82116ec7789b00125f8` |
| it014-qat | `dd801e73518bc096e1c729951e47e069b2626aa8155a847280ee8f9439f4793f` |
| it014-position | `85f3016b462cacf4b598dd4130d1ab16ec197452fb0a12e5a231b9d4f52a68c4` |

完整再训练还需要 zstd、支持 C++20 的 g++ 和支持 AVX2、FMA 的 x86-64 处理器。Git 保存了两份原生浮点激活、量化首层的全部原生输入、全部标签和 FEN。下例从归档恢复激活，编译固定原版上的提取器，然后重新训练。`feature_archive.py` 校验每块压缩指纹、解压指纹及整个 `.npy` 文件的指纹。[原生激活清单](data/manifest.json) · [量化输入分块](data/qat-inputs/manifest.json)

```sh
mkdir -p "$w"
bash "$j/build.sh"
python3 "$t/build.py" .cache/jqe "$w/extract"
cp "$t/data/fens.txt.gz" "$t/data/targets.npz" "$w/"
zstd -dqfc "$t/data/it014.npy.zst" > "$w/it014.npy"
zstd -dqfc "$t/data/xpl.npy.zst" > "$w/xpl.npy"
python3 "$t/feature_archive.py" --restore "$w/it014-inputs.npy"
export OPENBLAS_NUM_THREADS=1
python3 "$t/train.py" "$j/weights/it014.jqn" "$w/it014-fit.json" "$w/it014-fit.jqn" --tag it014 --work "$w" --extractor "$w/extract"
python3 "$t/train.py" "$j/weights/xpl-r5.jqn" "$w/xpl-fit.json" "$w/xpl-fit.jqn" --tag xpl --work "$w" --extractor "$w/extract"
python3 "$t/qat.py" "$j/weights/it014.jqn" "$w/qat-fit.json" "$w/qat-fit.jqn" --work "$w" --dense "$t/data/dense-teacher.npz" --extractor "$w/extract"
python3 "$t/position_features.py" "$w/extract" "$w/qat-fit.jqn" "$w/psqt"
python3 "$t/position_fit.py" "$w/qat-fit.jqn" "$w/position-fit.json" "$w/position-fit.jqn" --extractor "$w/extract"
```

# 揭棋残差模型 v1

这是一组在 AB-JChess 20261127 的 NNUE 上训练的新增权重，可以直接用于 Maskfish 261201。Maskfish 这个版本随附的网络解压后与 AB-JChess 发布包中的原始网络逐字节一致。运行时，新增权重已经合并进原有的棋子位置评分表，每个搜索节点仍只调用一次原有评估器。

## 生成与使用

从 AB-JChess 20261127 的正式发布包取出 `abjchess-20261127.nnue`，然后执行下列命令。生成权重只依赖 Python 3 标准库。脚本校验基底的 SHA-256，同时输出新网络的 SHA-256。

```sh
python3 model/materialize.py /path/to/abjchess-20261127.nnue .cache/jieqi-residual-v1.nnue
```

在 UCI 引擎中设置 `setoption name EvalFile value /absolute/path/to/jieqi-residual-v1.nnue`。本版合成网络的 SHA-256 为 `3ebe1fddf2d5ed7368a0fcde7b7476ccc8a542b54bfe41a0eac4b36dfbe8199c`。基底和引擎由相应上游发布，新增的完整权重见同目录 `residual.json`。[AB-JChess 发布页](https://github.com/lxsgx23/AB-JChess/releases/tag/AB-JChess-20261127) · [Maskfish 261201](https://github.com/nguyenhungitc/maskfish/releases/tag/261201)

## 训练与验证

训练语料由四场各 1,000 局的公开比赛组成。每次重放只按行棋方可见信息重建暗子池。选取 jqe 在长时限下搜索过、最终选择非吃子的局面，每四个半回合至多采样一次。训练标签为搜索分经校准后的期望得分（80%）与实战结果（20%）的加权平均。训练与验证按发牌种子隔离，两盘换边棋和跨比赛重复的相同发牌始终进入同一组。[数据集固定版本](https://github.com/devinokeefe/jieqi/tree/331a6e612a038c4a04cf980f7b9482910fd50078/results/formal)

模型对红黑双方共用同一组按棋子类别、相对行和对称列索引的权重。尚有暗子和全明局面各训练一张表，共 800 个系数。逻辑损失中加入 L2 正则，导出时逐项裁剪并以一半比例合并。共有 29,006 个训练局面和 6,255 个独立发牌组中的验证局面，后者来自 87 个不同发牌。

验证程序将同一批局面分别输入原始网络和新网络，记录引擎实际返回的分数。下表中的均方误差衡量静态输出对上述混合标签的拟合，对战胜率另由裁判程序测量。

| 验证局面 | 数量 | 原始网络均方误差 | 残差网络均方误差 |
|---|---:|---:|---:|
| 有暗子 | 5,834 | 0.012431 | 0.011829 |
| 全明 | 421 | 0.019993 | 0.019669 |

还原训练需要 NumPy、SciPy、Maskfish 261201 和其发布包中的压缩网络。使用数据仓库的上述固定版本，执行以下命令。每个训练数据文件的校验值记录在 `residual.json`，实测网络校验值和验证指标记录在 `validation.json`。

```sh
OPENBLAS_NUM_THREADS=1 python3 model/train.py --games /path/to/jqe/results/formal \
  --engine /path/to/maskfish --net /path/to/maskfish.nnue --out model/residual.json
python3 model/materialize.py /path/to/abjchess-20261127.nnue .cache/jieqi-residual-v1.nnue
OPENBLAS_NUM_THREADS=1 python3 model/validate.py --games /path/to/jqe/results/formal \
  --engine /path/to/maskfish --base /path/to/abjchess-20261127.nnue \
  --model .cache/jieqi-residual-v1.nnue --out model/validation.json
```

安静着排序网络、十一月搜索蒸馏和揭子期望曲线各自记录训练语料、完整参数和实战对局。[安静着排序](policy/) · [原生评估网络蒸馏](distill/) · [揭子期望校准](chance/)

# 用同局面的专家选择训练估值网络

公开长时限比赛提供实际选择的着法。对已经揭明的棋子走向空格的局面，引擎枚举同类全部合法着法，并从同一行棋方可见的暗子资料出发生成每个后继。该训练集有 50,804 个局面、1,149,479 个后继。每个局面的目标是提高专家着法相对其他着法的排序。最后两层专家网络作为起点，只更新原模型的直连权重和最终输出权重。

按发牌种子分组后，41,796 个局面用于拟合。对 9,008 个留出局面的 207,679 个后继用原生估值核重新计算，负对数似然从 2.346083 降至 2.273867，首选命中率从 30.606% 升至 31.772%，并列首位计入命中。完整原生结果和所有材料桶的训练参数均随仓库保存。[原生留出验证](expert-rank-native.json) · [冻结模型](expert-rank-768.json)

从仓库根目录运行如下命令重建完整的 768 通道 HNN。新模型可以直接装入 AB-JChess 20261127，SHA-256 为 `aeee653b9a88cee23c1d85934f7ff6b2688315d8d0127a1f80e44ce047fdc660`。

```sh
python3 challengers/compression/rank_fit.py .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  challengers/compression/expert-head-768.json challengers/compression/expert-rank-768.json \
  .cache/distilled/expert-rank-768.nnue
```

生成训练样本时使用 `rank_build.sh` 构建后继提取器。`rank_inputs.py` 对齐公开棋谱和行棋方可见 FEN，提取器逐手枚举合法着法。`rank_fit.py --choices ... --data ...` 按同一棋面分组拟合，训练集内部选择权重收缩比例。将军偏好和打分温度用于着法排序训练。最终评估仍使用 AB 原有的时间、材料与局面分桶机制。[公开训练棋谱版本](https://github.com/devinokeefe/jieqi/tree/331a6e612a038c4a04cf980f7b9482910fd50078/results/formal) · [固定的特征提取源码](https://github.com/nguyenhungitc/maskfish/tree/7b5fc71b8faa4a719245b220faf91e39060a8f44)

## 校准暗子搜索需要的绝对评价

单纯提高同一局面专家着法的排序，会使估值网络低估走棋方。在 541 个按发牌留出的官方 262,144 节点搜索标签上，原始排序模型的概率均方误差为 0.005594，其专家父模型为 0.003034。为保留搜索中的绝对数值，按材料桶用父模型的训练局面分数重新校准斜率和偏移。在 16,384 节点和 262,144 节点两组训练标签上，分别限制误差最多比父模型增大 1%，并取最大的可用排序更新比例，结果为 25%。[完整校准方案和候选值](expert-rank-calibrated.json)

冻结后，541 个深搜留出局面的实际概率均方误差为 0.002989，官方原始网络为 0.003354。9,008 个留出局面的原生专家着法负对数似然为 2.320715，首选命中率为 31.206%。两个结果分别衡量绝对评价和同局面的走法选择。[深搜留出记录](rank-calibrated-deep.json) · [原生排序验证](calibrated-rank-native.json)

```sh
python3 challengers/compression/rank_calibrate.py .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  challengers/compression/expert-head-768.json challengers/compression/expert-rank-768.json \
  challengers/compression/expert-rank-calibrated.json .cache/distilled/expert-rank-calibrated.nnue
```

校准后完整模型的 SHA-256 为 `96cbc84a31312361e3d68cf60d3e9f66cc1e5c2bc82fab2ec674d4b30dbc5af1`。

与官方 20261127 程序进行每步 8,192 节点的 32 对换色开发赛，校准模型取得 27 胜、0 和、37 负，实际胜率 42.19%。64 局全部通过逐手重放。[配对统计与颜色分项](../../experiments/dev-expert-rank-calibrated-8192/paired.json)

## 重建训练局面

Git 仓库保存完整的原生训练集，可以从 58 个分块解压还原。以下命令也可从 `model/distill/dataset.py` 生成的 FEN 和激活缓存重新生成同一结果。二进制训练集包含 1,149,479 条固定 800 字节的记录，共 919,583,200 字节。[完整训练数据与解压方法](../../research/data/rank-activations/) · [生成数据指纹与行数](rank-data-manifest.json)

```sh
bash challengers/compression/rank_build.sh /path/to/pinned-maskfish .cache/distill-work/rank-extractor
python3 challengers/compression/rank_inputs.py research/data/jqe-formal .cache/distill-work/fens.txt.gz | \
  .cache/distill-work/rank-extractor .cache/distilled/expert-head-768.nnue > .cache/distill-work/rank.bin
sha256sum .cache/distill-work/rank.bin
OPENBLAS_NUM_THREADS=1 python3 challengers/compression/rank_fit.py \
  .cache/AB-JChess-20261127/abjchess-20261127.nnue challengers/compression/expert-head-768.json \
  .cache/distill-work/retrained.json .cache/distill-work/retrained.nnue \
  --choices .cache/distill-work/rank.bin --data .cache/distill-work/full.npz
```

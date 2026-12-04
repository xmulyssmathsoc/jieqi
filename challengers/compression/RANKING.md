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

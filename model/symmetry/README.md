# 左右镜像的静态评估

官方 AB-JChess 20261127 在相同揭棋局面的左右镜像上会给出不同估值。对 3,200 个已有 262,144 节点搜索标签的局面，2,928 个局面的两个朝向分值不同，绝对差的中位数为 37 cp，95 分位数为 207.05 cp。用两朝向的平均分预测深搜索，在按发牌留出的 541 个局面上，期望得分的均方误差降低 3.92%。留出数据来自 87 份独立发牌。同一份发牌在不同对局、不同颜色出现的局面一起重采样。按这种配对方式计算的 95% 区间包含零，离线证据未达到预定的蒸馏门槛，本实验止于检验。[预先固定的检验方法](protocol.json) · [报告](study.json)

| 局面集合 | 原朝向 MSE | 左右镜像 MSE | 两朝向原生分数的平均值 MSE |
|---|---:|---:|---:|
| 训练分组，2,659 个局面 | 0.006947 | 0.006797 | 0.006744 |
| 留出分组，541 个局面 | 0.003354 | 0.003390 | 0.003223 |

原生分按 `sigmoid(cp/430)` 转成期望得分，杀棋标签取胜负端点。镜像平均先对两个朝向的原生分取算术平均，再做相同转换。留出分组的平均误差变化为 −0.000132，20,000 次发牌配对重采样的 95% 区间为 [−0.000309, 0.000031]。子力普通分标签的 494 个留出局面上，平均绝对误差分别为 553.88 cp、551.30 cp 和 550.75 cp。[带双方原生评估的逐局面记录](paired.jsonl.gz)

归档中的全部 120,429 个原始观察者局面也已用官方发布程序按两个朝向分别静态评分，原朝向的 120,429 个整数逐项匹配先前归档的训练激活元数据。110,528 个局面的朝向分值有差异，绝对差中位数为 39 cp，95 分位数为 202 cp。压缩数组 `cp` 的列依次是原朝向、左右镜像，行号与教师 FEN 顺序完全相同。[完整两列分数](all-scores.npz) · [文件指纹与数组形状](all-scores.json)

## 规则和特征核对

变换只把每一行的九条纵线倒序排列，棋子颜色、将帅所在行、行棋方、红黑暗子池、无吃子半回合数和回合数均按原 FEN 保留。3,200 个局面均通过镜像两次复原、映射后合法着法集合相等、将军状态相等以及教师着法镜像后合法的检查。

独立原生特征提取器检查了红黑两方共 6,400 个棋子位置特征集合。官方网络按将帅位置选择特征变换方向。将帅在中路时，镜像会交换归一化特征的纵线坐标。将帅偏离中路时，两块棋面的归一化输入相同。后一种情形共 1,483 个观察方向，其 128 个受威胁信息影响的累加器也逐项相等。所有镜像估值同时通过原版发布程序和原生提取器读回。

## 复现

先按[训练数据说明](../../research/data/distill-activations/)恢复两份 NumPy 文件，并准备[原版基准引擎](../../opponent/)、[裁判](../../arena/)与[原生提取器](../distill/)。从仓库根目录执行，工作目录内的提取器与 `full.npz` 放在一起。

```sh
export OPENBLAS_NUM_THREADS=1
work=.cache/distill-work
engine=.cache/AB-JChess-20261127/abjchess-android-x86_64
network=.cache/AB-JChess-20261127/abjchess-20261127.nnue
python3 model/symmetry/study.py --engine "$engine" --network "$network" \
  --extractor "$work/extractor" --corpus research/data/jqe-formal --data "$work" \
  --labels model/distill/deep-labels/teacher.jsonl --out model/symmetry
python3 model/symmetry/corpus.py --engine "$engine" --network "$network" \
  --fens research/data/teacher-inputs.fen.gz --activations "$work/full.npz" \
  --checks model/symmetry/paired.jsonl.gz --out model/symmetry
```

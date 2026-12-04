# 加入对手棋力差异的揭子期望校准

训练数据将十一月官方引擎的 16,384 节点搜索值与该局最终结果对应。拟合六个按暗子数分段的胜负曲线尺度，同时估计六种参赛组合的棋力差异，从而分离标签中长时限 jqe 与不同对手的胜率偏差。邻接阶段的系数共享平滑约束。按发牌种子留出的 1,190 个样本上，负对数似然由 0.24494 降为 0.24373。

实战时按观察者棋面的暗子数选取曲线，由官方 AB-JChess 搜索程序使用。12 个开发发牌换色，单线程、每着 50 毫秒，结果为 11 胜、0 和、13 负。[拟合结果](short.json) · [开发对局](../diagnostics/chance-calibrated-50/)

在仓库根目录运行以下命令。引擎透传常规 UCI 参数，网络通过 `EvalFile` 指定。

```sh
python3 opponent/prepare.py
python3 model/chance/fit.py --games /path/to/jqe/results/formal \
  --labels model/distill/labels/teacher.jsonl --out model/chance/short.json
model/chance/engine
```

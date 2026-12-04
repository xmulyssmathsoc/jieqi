# 逐种揭子分支估值的开局库

该候选复用 Maskfish 在线引擎和已发布的 AB-JChess 教师权重。开局库中的键是行棋者知道的完整 UCI 历史，镜像位置共用同一条数据。离线生成器只读取开发集历史的公开字段。首次暗吃后不再从开发棋谱扩展训练位置。

在初始位置先用 AB-JChess 分别找 4 个不同首着，消除左右对称。对每个备选着，枚举所有可能的揭子身份，在对方可见的每个后继位置各做一次清空搜索表的搜索。将对方分值取负后按 `sigmoid(cp/430)` 换算，按暗池中各身份的剩余数量加权平均，选均值最高者。身份概率精确，后继价值由有限节点的引擎估计。若发生暗吃，对方仅得知走子的揭子身份。该前瞻使用对方视角的估值，不能完整表示吃子方在之后利用私人信息的价值。

对已知高频红方首着的每种揭子结果同样考察 3 个黑方应对，再为各黑方揭子结果计算红方的下一着。预选着和后继子树各用 45 万（初始局面）、25 万（黑方首着）或 32.5 万节点（红方第二着单次估值）。随后对已有开发集中的其他早期局面加做 20 万至 60 万节点的直接教师搜索。树外着法由 Maskfish 常规搜索决定。

`teacher.jsonl` 保存每个局面的着法、候选、每种揭子的剩余数量、搜索分值、PV、目标节点数、UCI 报告和响应时间。`build.log` 记录训练进度。重建与运行示例为

~~~sh
python3 oracle/generate.py \
  --engine .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --net .cache/AB-JChess-20261127/abjchess-20261127.nnue \
  --development experiments/dev-stock-50/games.jsonl --out oracle/teacher.jsonl
python3 arena/match.py --candidate oracle/engine \
  --candidate-option EvalFile="$PWD/.cache/maskfish-261201/maskfish.nnue" \
  --baseline .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --baseline-option EvalFile="$PWD/.cache/AB-JChess-20261127/abjchess-20261127.nnue" \
  --movetime 50 --pairs 12 --seed 71437 --out experiments/dev-ab-oracle-50
~~~

本次生成 79 个位置，共用 226 次教师搜索，目标节点总计 6600 万。12 对独立开发布局的 50 毫秒预赛中，该策略胜 10、和 0、负 14；24 局均通过重放。按该次开发表现不晋级。见 [逐局记录](../experiments/dev-ab-oracle-50/games.jsonl)。

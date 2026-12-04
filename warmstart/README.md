# 从离线搜索子树学习走法顺序

基于官方 AB-JChess 的固定源码及原权重，用同一份修改后的二进制完成离线搜索和在线对弈。选择 419 个训练根局面，来自 `bandit/train` 开发对局前 8 个半回合的行棋方视角及其镜像。每个根都清空哈希表，再搜索 14 万到 200 万目标节点，导出搜索深度至少为 2、有推荐走法的置换表条目。详见逐次搜索的 [历史、节点和响应时间](searches.jsonl)。

模型保存 64 位局面键和推荐走法。局面键覆盖棋盘、行棋方和本方实际可见的双方暗子池。完整键由固定种子的 Zobrist 表生成，可用 [coverage.py](coverage.py) 独立重建。训练深度仅用于筛选；索引冲突时优先保存来自更深搜索、更常见开局的推荐。393,125 条教师记录归并为 301,579 个槽位。小端文件每条 11 字节，包含 8 字节键、2 字节走法和 1 字节训练深度，按槽序排列；压缩文件 3,088,625 字节。见 [模型](opening.tt.gz) 和 [校验值](training-result.json)。

引擎在每局 `ucinewgame` 时从文件顺序读入，直接写入常规 16 MiB 哈希表。在线搜索匹配完整键后仅用推荐着给裁判规则允许的走法排序，原引擎可照常覆盖该槽位。跨局传递评分、静态估值或将杀上下界会引入对重复局面、长将长捉历史和无吃子计数的依赖，此版本只迁移着法。原引擎本局搜索正常产生的置换表条目仍按原规则使用。

重新构建需 x86-64 AVX-512 ICL、C++20 编译器及官方 NNUE 权重。自定义补丁遵循被修改引擎的 GPL-3.0 或更新版本许可。源码版本与输入文件校验值见 [清单](training-manifest.json)。

~~~sh
ABJ_SOURCE=/path/to/AB-JChess bash warmstart/build.sh
python3 warmstart/restore.py
python3 arena/match.py --candidate warmstart/engine \
  --baseline .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --movetime 50 --pairs 32 --hash 16 --seed 514093 --out warmstart/dev-50
python3 arena/audit.py warmstart/dev-50
python3 warmstart/coverage.py warmstart/dev-50/games.jsonl
~~~

`python3 warmstart/train.py` 可从仓库记录的开发棋谱重新训练；`restore.py` 则从压缩模型还原运行时文件。覆盖率脚本衡量的是冻结模型是否包含实战到达的根局面，也核验命中局面的先验着法是否合法；实战中的覆盖率还会受到在线哈希替换的影响。

## 开发赛与覆盖率

在 32 对新布局的每步 50 毫秒实战中，候选 30 胜、3 和、31 负，实际胜率 46.875%，全部 64 局通过重放核验。候选行棋的 2,527 个局面中，冻结模型覆盖 139 个，其中 51 个超出训练根的精确走子历史，体现了子树和转置带来的覆盖。108 次引擎最终选择冻结表中建议的走法。实际覆盖改善没有转化为达到目标的胜率。见 [棋谱](dev-50/games.jsonl) 和 [覆盖率记录](dev-50/coverage.json)。

使用同一二进制、同一权重和同一节点数开关预训练表，6 个测试局面中有 2 个改变了首选着。每次重载均核实引擎实际导入 301,579 条记录。见 [冷启动与预热的逐局面对照](probe.json)。

# 揭棋对局裁判

裁判使用 9×10 棋盘，红方先行。每方除将帅外的 15 枚棋子分别均匀洗牌。暗子首次移动按起始位置的走法，落点公开亮明。吃暗子的真实身份仅告知吃子方。棋手只收到本方视角的 UCI 历史。每局启动新的两个引擎进程，每对两局复用同一份暗子布局并交换颜色。

原生裁判处理将死、困毙、长将、长捉和连续 80 个半回合无吃子的和棋。规则全文和重复局面裁决说明见 [RULES](referee/RULES.md) 和 [ADJUDICATION](referee/docs/ADJUDICATION.md)。裁判、发牌代码与原生测试取自 [Devin O’Keefe 的 jieqi，331a6e6](https://github.com/devinokeefe/jieqi/tree/331a6e612a038c4a04cf980f7b9482910fd50078)，保留其 [MIT 许可](referee/LICENSE)。

需要 Linux、Python 3.11 以上及支持 C++20 的 g++。从仓库根目录运行，例如

```sh
bash arena/build.sh
python3 arena/test_visibility.py
python3 arena/match.py \
  --candidate /path/to/candidate --candidate-option EvalFile=/path/to/candidate.nnue \
  --baseline /path/to/abjchess --baseline-option EvalFile=/path/to/official.nnue \
  --nodes 5000 --hash 16 --pairs 10 --seed 20261204 --out experiments/example
python3 arena/audit.py experiments/example
```

两方使用相同的 1 线程、哈希表空间及搜索预算，每步输入 `position startpos [moves ...]` 和 `go nodes N`，亦可选择 `--movetime MS`。节点限制是引擎收到的目标，某些引擎按批检查限制，实际节点可能超出。日志保存引擎报告的节点数、深度和耗时（若提供），以及裁判观测的响应时间。多个独立对局可用 `--jobs N` 并行。

每局结束就追加 `games.jsonl`。其中 `public` 是走法及暗子首次移动后揭出的身份，`capturer_only` 是被吃暗子的身份，只有行棋方在之后得到这项后缀。完整日志是赛后资料。出现引擎或协议故障、非法着、1000 半回合资源上限时，记作技术异常，该组不用于达标声明。运行在同目录恢复前会校验配置及模型、程序的 SHA-256。

每对布局由 `SHA256("jieqi-pair-v1/" + 总种子 + "/" + 从零开始的组号)` 的前八字节按小端解释，交给固定的洗牌算法生成。缺省无思考对手时间，无自动投降。总结中的 `win_rate` 为候选胜局除以计划总局数，候选胜局只计盘面胜，和棋得零。

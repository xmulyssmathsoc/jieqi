# DualProbe 双网络候选

主搜索使用 AB-JChess 20261127 的 768 维带威胁特征网络。对暗子身份逐种枚举并按概率加权的浅层搜索使用 20261030 的 256 维网络。它们共享合法着法生成器和总搜索预算，各自在两套权重与增量累加器上推理。浅层探测使用独立的转置表键盐。此实现对上游 20261127 版本恢复了第二个神经网络加载器和累加器，并在仅走小网的子树中延迟大网更新。衍生修改按 GPL-3.0 授权。[主引擎对应源码、许可证及贡献声明](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc) · [辅助权重来源](https://github.com/lxsgx23/AB-JChess/releases/tag/AB-JChess-20261031)

从项目根目录运行以下命令。默认构建使用本实验 CPU 对应的 AVX-512 ICL 指令集，其他 x86-64 平台可设置 `TIER=x86-64` 或选择上游支持的指令集。构建会使用固定版本的本地源码，`ABJ_SOURCE` 可指向已有克隆。

```sh
python3 opponent/prepare.py
python3 challengers/dualsearch/prepare_net.py
bash challengers/dualsearch/build.sh
python3 arena/match.py \
  --candidate .cache/dualsearch/bin/abjchess-x86-64-avx512icl \
  --candidate-option "EvalFile=$PWD/.cache/AB-JChess-20261127/abjchess-20261127.nnue" \
  --candidate-option "EvalFileSmall=$PWD/.cache/dualsearch/abjchess-20261030.nnue" \
  --candidate-option ChanceProbeSmall=1 \
  --baseline .cache/AB-JChess-20261127/abjchess-android-x86_64 \
  --baseline-option "EvalFile=$PWD/.cache/AB-JChess-20261127/abjchess-20261127.nnue" \
  --movetime 50 --jobs 1 --pairs 12 --seed 41001 --out experiments/dev-dualprobe-50
```

单独设置 `DUAL_BUILD=/tmp/jieqi-dual-check VERIFY_DUAL=1` 构建检查版，会在搜索中比较增量值与全盘重算值。运行时设置 `ABJ_DUALSTATS` 为日志路径可以收集两种网络分别评估了多少次。


## 权重消融

第二个辅助模型从同一 768 维主网中移除 JQT1 的威胁特征表，保留棋子位置特征、暗子余量和全部输出层。运行下列命令可逐字节重建这一衍生模型。

```sh
python3 challengers/dualsearch/ablate.py \
  .cache/AB-JChess-20261127/abjchess-20261127.nnue .cache/dualsearch/aux-piece-only.hnn
```

使用 `compare_aux.py` 在 24 盘开发对局中，每八个半回合分别抽取红、黑各一个可用局面，覆盖 394 个局面。以原始威胁网络的静态估值为参照，十月小网的平均绝对误差为 281.82 cp，去威胁表模型为 107.69 cp。每个局面的两种估值均保存在此目录的 `fidelity-*.json`。平均误差来自这些开发局面的棋盘，不代表对局胜率。辅助网络在比赛中只接收本方可见的历史。

## 对战结果

使用相同 12 组洗牌布局，候选与对手互换颜色，各限一线程、16 MB 哈希、每着 50 毫秒。十月 256 维辅助网络取得 8 胜 1 和 15 负，胜率 33.33%。去除威胁表的 768 维辅助模型取得 10 胜 0 和 14 负，胜率 41.67%。这两次开发实验均未达到立项胜率，所有 48 盘对局均通过逐手重放。[十月小网实验](../../experiments/dev-dualprobe-50) · [去威胁表实验](../../experiments/dev-dualablate-50)

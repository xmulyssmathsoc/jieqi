# JQE 揭棋候选

JQE 使用独立实现的 256 通道 JQN 评估网络。这里保留原版 it014 及探索训练得到的 xpl-r5 权重、构建本机程序所需的 C++ 源码和 MIT 许可。源码固定到 [devinokeefe/jieqi 331a6e6](https://github.com/devinokeefe/jieqi/tree/331a6e612a038c4a04cf980f7b9482910fd50078)。运行 `bash challengers/jqe/build.sh` 后，UCI 棋手在 `.cache/jqe/jqe`，用 `EvalFile` 指定一个 JQN 文件。文件指纹见 [sha256.txt](sha256.txt)。

公开棋谱中 it014 对 AB-JChess 有 701 胜、24 和、275 负。该场使用 2026 年 **9 月 11 日**的 AB 网络、每方 8 线程和 60 秒加 0.6 秒钟制。项目的 [reference-50](reference-50) 对局重新使用 **11 月 27 日**的官方 AB 程序与权重，双方单线程、每步 50 毫秒。[历史协议及对手指纹](../../research/data/jqe-formal/f60t8-v015g-abjchess/manifest.json)

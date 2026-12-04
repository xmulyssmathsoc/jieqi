# 深浅搜索差值网络

这个 768 通道的揭棋 NNUE 使用同一局面的两种搜索深度训练输出层。候选在两批换色开发赛中分别取得 15 胜 9 负、36 胜 1 和 27 负。独立比赛使用新的 100 对布局，双方都运行 AB-JChess 20261127 的官方二进制。200 局取得 98 胜、3 和、99 负，胜率 49.0%，按发牌重采样的 95% 区间为 43% 至 55%。[训练方法与搜索标签](../../model/distill/README.md) · [赛前冻结配置、棋谱及最终结果](../../experiments/holdout-depth-50)

以下命令从仓库根目录还原完整网络。解压后为 25,804,928 字节，SHA-256 为 `3087897218e1b3668b95ae6b23ca8c386b8b3a22fc754addeee6699b6693f3d3`。

```sh
cat artifacts/depth-768/student.nnue.xz.part1 artifacts/depth-768/student.nnue.xz.part2 | xz -dc > depth-768.nnue
sha256sum depth-768.nnue
```

在官方引擎中把 UCI 的 `EvalFile` 指向这个文件的绝对路径即可使用。基底取自 [AB-JChess 20261127](https://github.com/lxsgx23/AB-JChess/releases/tag/AB-JChess-20261127)，源码与许可见[上游项目](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc)。本次拟合后的全部输出层参数也已[单独保存](../../model/distill/student-768-depth.json)。

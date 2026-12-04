# 原生走法排序模型 v1

`engine.xz` 解压后是完成限时独立验证的 UCI 程序，包含从揭棋棋谱学习的走法排序权重。适用于本实验使用的 Linux x86-64 Zen 5 与 AVX-512 指令集；其他 CPU 需重新构建。外部 NNUE 使用官方 20261127 网络。该版本记录为 85 胜、9 和、106 负。[独立对局](../../experiments/holdout-native-policy-50)

在仓库根目录解压后运行。通过 `uci`、`isready` 和 `position startpos` 初始化，随后可用 `go movetime 50` 请求落子。

```sh
python3 opponent/prepare.py
xz -dc artifacts/native-policy-v1/engine.xz > .cache/AB-JChess-20261127/jieqi-policy-v1
chmod +x .cache/AB-JChess-20261127/jieqi-policy-v1
(cd .cache/AB-JChess-20261127 && ./jieqi-policy-v1)
```

`corresponding-source.tar.gz` 带有应用补丁后的源代码、构建脚本和上游许可证。构建过程和原始学习系数也在仓库内。[构建说明](../../native/README.md) · [走法模型](../../model/policy)

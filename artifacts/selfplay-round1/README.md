# 第一轮自对弈网络

压缩包里是可直接载入 AB-JChess 20261127 的完整 NNUE 网络。模型用 512 局新生成的自对弈棋谱更新。与官方发布版交换红黑对战，每步 50 毫秒，取得 30 胜、1 和、33 负。64 局全部通过重放。[棋谱与评测](../../selfplay/round1/development) · [训练数据、代码和命令](../../selfplay/README.md)

从仓库根目录执行以下命令。预期解压后的 SHA-256 为 `97b41b3127ca195a1990458a41944f9d8485f6db1cd8b7580b0003a69578a9ef`。

```sh
cat artifacts/selfplay-round1/round1.nnue.xz.part1 artifacts/selfplay-round1/round1.nnue.xz.part2 | xz -dc > round1.nnue
sha256sum round1.nnue
```

基底来自 [AB-JChess 20261127](https://github.com/lxsgx23/AB-JChess/releases/tag/AB-JChess-20261127)。该项目按 GPLv3 发布，第三方作者信息和许可见[上游源码](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc)。本仓库提供完整的[父网络更新](../../model)和[本轮网络更新](../../selfplay/round1/model)，两步即可从上游权重无损重建该文件。

要自己对战，可在 Linux x86-64 上执行以下命令。两方都使用官方程序，裁判只给候选方加载刚解压的网络。

```sh
python3 opponent/prepare.py
bash arena/build.sh
engine=.cache/AB-JChess-20261127/abjchess-android-x86_64
baseline=.cache/AB-JChess-20261127/abjchess-20261127.nnue
python3 arena/match.py --candidate "$engine" --candidate-option "EvalFile=$PWD/round1.nnue" \
  --baseline "$engine" --baseline-option "EvalFile=$PWD/$baseline" \
  --movetime 50 --hash 16 --pairs 2 --seed 427115 --jobs 1 --out .cache/try-round1
```

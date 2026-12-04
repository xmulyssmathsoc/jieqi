# Maskfish 揭棋走法排序模型

这个 UCI 程序在 Maskfish 搜索中使用根据公开长时限棋谱训练的走法排序参数，同时加载官方 AB-JChess 20261127 的 NNUE。每步 8,192 节点、双方单线程和 16 MiB 哈希表，在 100 对新发牌的 200 局独立对战中取得 **103 胜、6 和、91 负，胜率 51.5%**。按发牌成对重采样的 95% 区间为 44.5% 至 58.5%。[逐局棋谱与评测](../../model/diagnostics/quiet-policy-secondary-8k) · [学习参数和训练方法](../../model/policy)

在 Linux x86-64 上，从仓库根目录运行以下命令，恢复比赛使用的程序并进行两对测试。提供的二进制按研发机的原生 CPU 指令集编译。

```sh
python3 opponent/prepare.py
bash arena/build.sh
mkdir -p .cache/maskfish-policy
xz -dc artifacts/maskfish-policy/engine.xz > .cache/maskfish-policy/engine
chmod +x .cache/maskfish-policy/engine
official=.cache/AB-JChess-20261127/abjchess-android-x86_64
net="$PWD/.cache/AB-JChess-20261127/abjchess-20261127.nnue"
python3 arena/match.py --candidate .cache/maskfish-policy/engine --candidate-option "EvalFile=$net" \
  --baseline "$official" --baseline-option "EvalFile=$net" --nodes 8192 \
  --hash 16 --pairs 2 --seed 427116 --jobs 1 --out .cache/try-maskfish-policy
```

解压后程序的 SHA-256 为 `00dac8c68b7ce811254834ea8ff1591f242d01a6d629cae80c7ed8b4d8e4c5ad`。对应 GPLv3 源码包包含本次学习到的整数权重、修改后的 C++、构建脚本、作者名单及许可证。解包后执行 `bash build.sh` 即可按本机指令集重新构建。固定上游版本为 [Maskfish 7b5fc71](https://github.com/nguyenhungitc/maskfish/tree/7b5fc71b8faa4a719245b220faf91e39060a8f44)。

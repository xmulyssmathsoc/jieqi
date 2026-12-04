# 专家着法排序训练集

该目录保存全部 1,149,479 个揭明棋子非吃着法后继的原生激活，共 919,583,200 字节。每条原始记录宽 800 字节，前 32 字节是 8 个小端 32 位整数，依次为局面编号、专家选择标志、材料桶、对手视角估值、材料值、无吃子步数、将军标志和原生着法编码。其余 768 字节为 NNUE 输入激活。

每块先将 800 字节的定长记录转为 800 列，再使用 Zstandard 独立压缩。清单记录各块起始行、行数、压缩档及原始块的 SHA-256。完整还原流的 SHA-256 为 `520833d8edbd7386d9cbfe5cad976fa6dee67853b94796d0b403b3d5d29e98b4`。[训练数据来源与生成指纹](../../../challengers/compression/rank-data-manifest.json) · [训练方法](../../../challengers/compression/RANKING.md)

从仓库根目录执行以下命令即可检查全部块并恢复原始的 `rank.bin`。需要 Python、NumPy 和 zstd 命令行工具。只校验数据可使用 `--verify`。

```sh
python3 research/data/rank-activations/codec.py --restore .cache/distill-work/rank.bin
sha256sum .cache/distill-work/rank.bin
```

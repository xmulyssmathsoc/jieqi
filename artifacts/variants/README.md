# 实验模型权重归档

这里保存 23 个模型的逐字节无损差分，覆盖 128 至 896 通道的蒸馏、专家排序、威胁特征投影、自对弈和中间权重。展开共 478,174,192 字节。所有差分都以同一个官方网络为基底。每个差分在生成时实际解压，并与参加实验的原文件逐字节比较。[模型名称、字节数及 SHA-256](models.json)

在仓库根目录执行以下命令，可用 Python 3 与 zstd 恢复进入正式独立验证的深浅搜索差值模型。将第二条命令的模型名称换成清单里的其他名称即可恢复对应权重。

```sh
python3 opponent/prepare.py
python3 artifacts/variants/restore.py student-768-depth depth-768.nnue
```

程序会核对基底、差分以及完整输出的 SHA-256。预期的官方基底来自 [AB-JChess 20261127](https://github.com/lxsgx23/AB-JChess/releases/tag/AB-JChess-20261127)。其源码和许可见[上游仓库](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc)。训练程序、训练得到的参数及实验棋谱见[神经网络蒸馏](../../model/distill)和[搜索及排序实验](../../challengers/compression)。

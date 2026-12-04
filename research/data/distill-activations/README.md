# 揭棋蒸馏训练激活数据

这里保存 120,429 个观察者局面的两份原始 NumPy 训练文件。`full.npz` 包含原始神经网络的激活、第一层教师目标、局面信息和按发牌划分的训练标记。`corrected.npy` 保存同一批局面在投影威胁特征变换器下的激活。数据顺序对应 [教师局面](../teacher-inputs.fen.gz)，训练和特征说明见[蒸馏模型](../../../model/distill/)。

在仓库根目录运行一条命令即可恢复两份文件。需要 Python 3 和支持 `--patch-from` 的 zstd，归档和复核使用 zstd 1.5.7。

```sh
python3 research/data/distill-activations/restore.py .cache/distill-work
```

| 恢复文件 | 原始字节 | SHA-256 | Git 分块数 |
|---|---:|---|---:|
| full.npz | 103,449,975 | `ac172fe570e98fb2d140b602544ef63c0e229e540ac8e920434b8c8de86ce698` | 6 |
| corrected.npy | 92,489,600 | `72818a709d426b4a2d0310551ed064ede8f88d50b4c0db079df4c03c8a3e8d41` | 3 |

两份原始文件共 195,939,575 字节。归档共 48,729,526 字节，分成 9 块，每块至多 6 MiB。恢复脚本按清单顺序检验分块并解压 `full.npz`，再以恢复出的 `full.npz` 作为 zstd 字典解压 `corrected.npy`，逐一核对完整文件长度与 SHA-256。存档时另将两份恢复文件与训练目录中的原件执行了逐字节比较。[分块长度与校验值](manifest.json) · [实测复核](verification.json)

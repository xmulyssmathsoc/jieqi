# 384 通道揭棋学生网络

此文件是从 AB-JChess 20261127 网络蒸馏、经量化并实际参加开发对局的完整 HNN 权重。解压后的 SHA-256 为 `39407e005265fef5ba471171e7fe87af1dc24c95f45a65ebfb0dc4885f0e9015`。网络用学习到的棋子与暗子特征近似原有威胁特征；本次对战将其作为双网络搜索的辅助模型。

```sh
xz -dc artifacts/projected-384/student-384.nnue.xz > student-384.nnue
sha256sum student-384.nnue
```

比较双方、选择参数和原始胜负见[开发对局](../../model/diagnostics/projected-anchor-50)。基底来自 [AB-JChess 20261127](https://github.com/lxsgx23/AB-JChess/releases/tag/AB-JChess-20261127)，该项目按 GPLv3 发布；作者与第三方声明见[原始源码与许可证](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc)。本次训练、重建完整网络和校验的步骤见[蒸馏说明](../../model/distill/README.md)。

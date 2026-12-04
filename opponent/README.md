# AB-JChess 对手

2026 年 12 月 4 日核对 GitHub 时，最新正式发布是 2026 年 11 月 27 日的 AB-JChess-20261127。比赛使用发布者提供的 x86-64 可执行文件及配套网络。发布包中的 Android x86-64 版本静态链接，可以在本项目的 Linux x86-64 主机上直接运行。[上游发布](https://github.com/lxsgx23/AB-JChess/releases/tag/AB-JChess-20261127)

在 Linux x86-64 和 Python 3.11 及以上版本运行以下命令。脚本以 SHA-256 核对发布 ZIP、程序和网络，然后检查 UCI 名称与基准搜索节点数，最后打印可执行文件的绝对路径。可用 `--archive PATH` 传入预先下载的发布 ZIP。

```sh
python3 opponent/prepare.py
```

UCI 名称为 `AB JChess 2`，网络为 `abjchess-20261127.nnue`，深度 7 的上游六局面 bench 合计 38,074 节点。验证的输出保存在同目录的日志。发布文件和网络从原作者的 GitHub Release 获取，各文件指纹见 [release.json](release.json)。

该发布标签指向 `e5249e81`，其源码目录的 README 描述了十月版。发布几分钟后上传的 `26ed809b` 源码明确对应十一月版，支持 JQT1 威胁网络。我们另以 GCC 14.2 和上游 `build_tier.sh x86-64-vnni512` 编译该提交，六个深度 5 基准局面的最佳走法、评估值和逐局节点数均与发布程序一致，合计 15,068 节点。上游引擎源码按 GPLv3 发布。[十一月源码及声明](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc/abjchess)

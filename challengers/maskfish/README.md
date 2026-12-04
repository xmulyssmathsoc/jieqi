# Maskfish 对照候选

Maskfish 使用标准 9×10 暗子揭棋规则。它支持 UCI 单方可见的走步后缀和双方暗子余量。许可证为 GPL-3.0，发行包内含许可证和作者名单。[源码及规则](https://github.com/nguyenhungitc/maskfish/tree/ed7164f591fdbd52c0a9583c7f631076b00e51ed) · [261201 发行包](https://github.com/nguyenhungitc/maskfish/releases/tag/261201)

从仓库根目录运行 `bash challengers/maskfish/prepare.sh`，即可在 `.cache/maskfish-261201/` 取得经 SHA-256 校验的 Linux x86-64 可执行文件与网络。程序自动选择本机指令集。发行版网络为 768 宽的 HNN。启动时指定 `EvalFile` 为网络绝对路径并检查 `EvalFile loaded`。可执行程序、原权重及许可证可从发行包重建。

`retuned.json` 保存上游 12 月 3 日基于同一网络调整的 16 个 UCI 参数。在 261201 发行版设置这些值，即可比较两套搜索参数。该提交还记录了上游短时限和长时限对照实验。此处使用的配置与公开权重来源清晰，项目自身的结果另由对局日志生成。[参数提交](https://github.com/nguyenhungitc/maskfish/commit/7b5fc71b8faa4a719245b220faf91e39060a8f44)

2026 年 12 月 4 日的启动测试中，发行版加载了 `maskfish.nnue`，对初始局面执行 `go nodes 5000`，给出的着法为 `a3a4`。搜索报告深度 6、5,441 节点。文件压缩格式可以不同；模型研发时也比较解压权重，避免将重新封装误算为新模型。

使用 16 个上游调参值进行对照开发赛，每着 50 毫秒，单线程、16 MB 哈希。同一暗子布局换色后的 24 局取得 12 胜 1 和 11 负，胜率 50.00%。24 局均通过重放。运行入口为 `python3 challengers/maskfish/play_match.py`，预算、种子和输出目录沿用裁判参数。[原始走法、配置和汇总](../../experiments/dev-mask-tuned-50)

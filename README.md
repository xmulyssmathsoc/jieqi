# 揭棋

这是一个研发 9×10 揭棋模型的实验仓库。对手为官方 **AB-JChess 20261127**。目标是在独立发牌、交换红黑、双方资源相同的对局中，胜局占全部对局的比例超过 55%。和棋单独记录。

## 独立验证

| 候选 | 双方搜索预算 | 胜 / 和 / 负 | 胜率 | 按发牌配对的 95% 区间 |
|---|---|---|---|---|
| Maskfish + 学习根节点搜索顺序 | 单线程，每步 8,192 节点 | 101 / 6 / 93 | 50.5% | 45.0%–56.5% |
| 暗吃身份推断 + 原生 AB 搜索 | 单线程，每步 50 ms | 95 / 8 / 97 | 47.5% | 42.0%–53.0% |
| 官方 AB 搜索 + 深浅搜索差值 NNUE | 单线程，每步 50 ms | 98 / 3 / 99 | 49.0% | 43.0%–55.0% |
| 原生 AB 搜索 + 学习安静着排序 | 单线程，每步 50 ms | 85 / 9 / 106 | 42.5% | 36.5%–48.5% |
| Maskfish + 学习安静着排序 | 单线程，每步 8,192 节点 | 103 / 6 / 91 | 51.5% | 44.5%–58.5% |

每组使用 100 份新布局，每份交换红黑进行两局。深浅差值模型在开发赛中先取得 15/24 胜，再取得 36/64 胜。冻结权重后，200 局独立验证取得 98 胜。四组共 800 局独立验证均已逐局重放，最高实测胜率为 51.5%。[下载该候选、运行命令及对应源码](artifacts/maskfish-policy) · [暗吃身份推断正式赛](experiments/holdout-inference-50) · [深浅差值正式赛与冻结记录](experiments/holdout-depth-50) · [完整模型下载](artifacts/depth-768) · [原生排序限时赛](experiments/holdout-native-policy-50) · [等节点正式赛](model/diagnostics/quiet-policy-secondary-8k) · [评测约定](research/protocol.md)

## 运行与复查

在 Linux x86-64 上，从仓库根目录运行以下命令，可获取并校验官方引擎、构建裁判，并按原始发牌和每手记录核查 200 局限时验证。

```sh
python3 opponent/prepare.py
bash arena/build.sh
python3 arena/audit.py experiments/holdout-native-policy-50
python3 research/summarize.py experiments/holdout-native-policy-50
```

自行对局时，使用各模型说明中的构建命令，再把两个可执行文件交给裁判。原生优化版针对 AVX-512 ICL 指令集。可复现的权重以完整学习参数或相对固定基底的无损表示保存。准备程序按指纹获取第三方原始发布包。[原生模型](native/README.md) · [排序策略](model/policy/README.md) · [NNUE 残差模型](model/README.md) · [双方对局命令](arena/README.md)

## 研发记录

- [逐项实验表](research/results.tsv)列出使用不同模型、预算和样本进行的对局。[Git 提交记录](https://github.com/xmulyssmathsoc/jieqi/commits/main/)
- [搜索调参](tuning/README.md)、[开局策略](book/README.md)和[按实际胜负训练开局](bandit/README.md)包含策略、训练记录及开发结果。
- [网络蒸馏](model/distill/README.md)包含不同宽度的学习权重、真实教师标签与重训命令。[双网络搜索](challengers/dualsearch/README.md)记录了主网络与辅助网络的使用方式。

可以直接下载[已编译的原生候选和对应源码](artifacts/native-policy-v1)，或下载[完整 384 通道蒸馏网络](artifacts/projected-384)。我们从远端干净检出构建了裁判，重放两组共 400 局独立验证，并用官方程序载入下载和重建的网络执行搜索。[远端复核日志](research/readback/verified-3c24962.log)

第一轮本地自对弈生成 512 局、39,816 条逐步记录。训练按布局留出 107 局。更新后的网络在每步 50 毫秒的 64 局开发赛中取得 30 胜、1 和、33 负。开放[完整 NNUE 下载](artifacts/selfplay-round1)、[训练与验证数据](selfplay/round1/shards)和[逐局记录](selfplay/round1/development)。另一个用公开专家局面训练的网络在每步 8,192 节点的 64 局开发赛中取得 35 胜、29 负。在每步 50 毫秒的另一批 48 局中取得 21 胜、2 和、25 负。[专家网络与完整参数](challengers/compression)

[23 个实验权重](artifacts/variants)以相同的官方基底作无损差分保存。每个都已展开与原文件逐字节核对。还保存了[蒸馏激活训练集](research/data/distill-activations)和[1,149,479 个合法着法后继的原始激活](research/data/rank-activations)，两者均附分块清单、恢复程序与原始 SHA-256。

从 GitHub 的独立检出中复原了 23 个实验权重和 1,115,522,775 字节的原始激活，并重新构建裁判，重放前三组全部 600 局独立验证。第四组 200 局也已从独立的远端提交重新下载并逐局重放。[第四组远端复核](research/readback/action-aa44406.log) · [数据和棋谱复核日志](research/readback/data-545e707.log) · [23 个模型的复原哈希](research/readback/variants-545e707.log)

第二轮本地自对弈将每步搜索提高到 32,768 节点。1,024 局共 81,371 手，其中 813 局用于训练、211 局按布局留出。全部记录均已通过规则及观察者视角检查。[第二轮原始棋谱](selfplay/round2/shards) · [数据审计](selfplay/round2/data-audit.json)

第三轮用同一官方搜索程序分别加载原版 NNUE 与重新训练的末层。新网络把公开局面的深搜分值、自对弈局面的深搜分值和真实胜负合在一次拟合中。在 32 副新开发布局、每步 8,192 节点下，候选取得 **36 胜、0 和、28 负（56.25%）**，按布局配对的 95% 区间为 46.875% 至 65.625%。64 局全部通过重放。独立验证固定为另外 100 副牌、交换红黑共 200 局。[第三轮训练与逐手开发记录](selfplay/round3) · [完整权重的无损恢复](artifacts/variants) · [独立赛前冻结](experiments/holdout-joint-8192/freeze.json)

第二轮自对弈网络在每步 50 毫秒的 64 局开发赛取得 29 胜、1 和、34 负。排序模型在同一批 32 副开发布局上以每步 65,536 节点比较，第一版取得 35 胜、2 和、27 负，第二版取得 27 胜、3 和、34 负。两版的实测每手响应中位数分别为 56.91 和 76.92 毫秒，各自对局中的官方对手为 55.58 和 54.07 毫秒。[第二轮棋谱](selfplay/round2/development) · [排序模型逐组计时与统计](policy2/depth-study/contrast.json)

第六组在开发赛取得 22/32 和 37/64 胜。冻结模型后，在 100 副新牌上换色取得 **101 胜、6 和、93 负（50.5%）**。200 局全部重放，另用双方引擎重新搜索，16,742 手最佳走法与实赛全部一致。双方同设每手 8,192 节点，复演实测每手平均访问节点分别为候选 8,669.32、官方 8,644.06。[正式报告和逐手节点计数](experiments/holdout-root-effort-8192/result.md) · [模型与训练记录](rootpolicy/README.md)

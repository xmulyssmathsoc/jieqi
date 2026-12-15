# 第三轮自对弈估值模型

在 32 份新发牌上交换红黑，用同一官方 AB-JChess 20261127 引擎对战。每方一线程、16 MiB 哈希、每步 8,192 节点，双方仅使用的 NNUE 不同。第三轮模型取得 **36 胜、0 和、28 负，胜率 56.25%**。按发牌配对重采样的 95% 区间为 46.875% 至 65.625%。执红 17 胜、15 负，执黑 19 胜、13 负，技术故障为零。64 局全部通过重放。这组结果用于挑选候选。[赛前冻结](development/freeze.json) · [出场文件与命令参数](development/manifest.json) · [逐手棋谱](development/games.jsonl) · [分色统计](development/analysis.json) · [重放记录](development/audit.log)

## 训练数据与目标

固定官方原版 NNUE 的特征变换和前部神经层，允许 16 个子力与暗子状态分组分别调整原生输出层的 32 个整数权重和一个偏置。第二轮更新的是另一层的旁路神经元。本轮直接从官方基底开始，训练数据结合三种监督信号，所有局面沿用原始发牌的训练或留出归属。[参数与开赛计划](plan.json) · [拟合代码](fit.py)

| 监督信号 | 训练局面 | 留出局面 | 数据来源 |
|---|---:|---:|---|
| 公开棋谱中同一局面的 16,384 与 262,144 节点分值 | 1,851 | 393 | [短搜索](../../model/distill/labels/teacher.jsonl) · [深搜索](../../model/distill/deep-labels/teacher.jsonl) · [原始激活和发牌分组](../../research/data/distill-activations/) |
| 自对弈中同一局面的 4,096 与 131,072 节点分值 | 804 | 210 | [冷启动配对搜索原始报告](../round2/probes/) |
| 自对弈实际胜负及同侧未来搜索 | 32,505 | 7,790 | [1,024 局自对弈完整轨迹和对应发牌](../round2/shards/) |

每次拟合把原模型的短搜索分作为参考，预测加上原生末层改变量后的胜率。配对分值使用 400 cp 逻辑函数尺度，深浅差在训练时截到 ±400 cp，两次搜索均保留绝对值小于 2,500 cp 的普通分。自对弈实际胜负项的参考分来自当步 32,768 节点搜索，目标中 65% 来自实际胜负，35% 继承第二轮定义的当前、未来和终局混合目标。样本权重依次为 1、2 和 0.09。训练后将每组更新缩至 0.8 并量化，保留原有的整数推理顺序。每个原始自对弈数据分片和对应教师文件都有内容指纹。[完整训练输入指纹与指标](model/metrics.json) · [第二轮目标定义](../round2/README.md)

| 留出监督信号 | 原版搜索分交叉熵 | 加入已量化静态改变量后的交叉熵 |
|---|---:|---:|
| 公开局面深搜索 | 0.433006 | 0.433058 |
| 自对弈局面深搜索 | 0.438046 | 0.437650 |
| 自对弈实际胜负 | 0.445831 | 0.445821 |

上表的模型列采用同一次原版搜索分，加上两个网络单次静态评估的实际差。开发赛中双方分别使用自己的网络搜索整盘。训练程序还将 Python 整数前向实现和原生候选提取器在全部 40,295 个自对弈局面上逐项核对。[训练日志](training.log)

## 恢复与复查

从仓库根目录执行以下命令即可从官方基底和完整末层系数还原 25,804,928 字节的比赛模型。SHA-256 为 `91cffef4ef9fe500d4832cc499392102b3c18995d12371a28c2b150dadca77b1`。第二次独立拟合与单独还原均已和出场文件逐字节对照。[完整末层权重](model/head.json) · [重复拟合日志](retrain.log)

```sh
python3 opponent/prepare.py
base=.cache/AB-JChess-20261127/abjchess-20261127.nnue
python3 model/distill/restore.py "$base" selfplay/round3/model/head.json .cache/selfplay/round3.nnue
bash arena/build.sh
python3 arena/audit.py selfplay/round3/development
python3 research/summarize.py selfplay/round3/development
```

完整重训需要 Python 3、NumPy、SciPy、zstd 和 C++20 编译器。激活提取器使用固定版本 Maskfish 源码。下面将重训产物写入独立的临时输出目录。[提取器上游版本](https://github.com/nguyenhungitc/maskfish/tree/7b5fc71b8faa4a719245b220faf91e39060a8f44) · [原始公开棋谱](../../research/data/jqe-formal/)

```sh
git clone https://github.com/nguyenhungitc/maskfish .cache/selfplay/maskfish-source
git -C .cache/selfplay/maskfish-source checkout 7b5fc71b8faa4a719245b220faf91e39060a8f44
bash model/distill/build.sh .cache/selfplay/maskfish-source .cache/selfplay/extractor
python3 research/data/distill-activations/restore.py .cache/selfplay/activations
base=.cache/AB-JChess-20261127/abjchess-20261127.nnue
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m selfplay.round3.fit \
  --base "$base" --extractor .cache/selfplay/extractor \
  --public-activations .cache/selfplay/activations/full.npz \
  --out .cache/selfplay/round3-refit --net-out .cache/selfplay/round3-refit.nnue
cmp .cache/selfplay/round3-refit.nnue .cache/selfplay/round3.nnue
```

独立核查从六个公开原始棋谱归档重新提取 120,429 个观察者局面，检查两轮自对弈的 121,187 手记录，并重放第三轮比赛的全部 5,134 手。训练与留出的发牌无重合，不同发牌仍可走到同一观察局面。两组中共有 256 个重复的完整 FEN。按留出记录计，393 个公开深搜样本中有 0 个局面曾在训练中出现，210 个自对弈深搜样本中有 6 个，7,790 个实际胜负样本中有 373 个。[独立校验脚本](verify.py) · [分割、指纹和重放结果](verification.json)

## 独立验证

开发赛通过后，同一冻结网络在 100 对新布局、200 局独立验证中取得 98 胜、5 和、97 负，实际胜率为 49.0%，配对 95% 区间为 42.5% 至 55.5%。200 局已全部重放。[冻结协议](../../experiments/holdout-joint-8192/replication.md) · [独立验证结果](../../experiments/holdout-joint-8192/result.md)

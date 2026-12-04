# 本机优化的 AB 搜索与学习走法排序

在官方 AB-JChess 20261127 对应的固定源码上，使用 GCC 14、本机 AVX-512 指令和上游六个公开局面的深度 12 搜索生成编译器优化剖面。延迟更新版本在生成后继局面时保存棋盘和占用、棋子角色及颜色的位棋盘；只有需要 NNUE 评估时才生成威胁特征增减项。该版本与官方程序使用同一网络。学习排序版本还将模型组从长时限棋谱拟合的权重用于安静着排序。

源码固定到 [AB-JChess 26ed809b](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc)。补丁与派生构建遵循上游 GPL-3.0-or-later，版权和第三方声明随上游源码一并取得。[声明](https://github.com/lxsgx23/AB-JChess/blob/26ed809bed760f112455f17126983ed5bf1e51bc/THIRD_PARTY_NOTICES.md)

## 重建

在支持 AVX-512 ICL 指令集的 Linux x86-64、GCC 14 环境下，从仓库根目录执行。需要 git、Python 3、patch 和 bash。

```sh
python3 opponent/prepare.py
LAZY_BITBOARDS=1 QUIET_POLICY=1 BUILD="$PWD/.cache/native-abj-policy" bash native/build.sh
```

可执行文件位于 `.cache/native-abj-policy/bin/abjchess-x86-64-avx512icl`，相邻的模型链接指向已校验的官方权重。学习策略的整数权重来自 [order.json](../model/policy/order.json)。通过环境变量 `ABJ_SOURCE` 可指定本地已经检出的固定源码。仅选 `LAZY_BITBOARDS=1` 可重建等价搜索的延迟更新版本，省略两个开关可重建原始搜索的 PGO 对照。各版本使用独立的 BUILD 目录。

## 速度与对战

官方 Android x86-64 可执行文件在本机实际选择 `x86-64-avx512icl` 指令集和 768 通道威胁网络。对照程序同样每局使用单线程、16 MiB 哈希表和相同时限。

`bench.py` 交替运行双方深度固定的六局面基准，逐一核对每条结果的走法、评分和搜索节点。PGO 对照在三轮交替测试中的中位吞吐量为当批官方程序的 81.9%。延迟特征版本在另一批五轮交替测试中达到当批官方程序的 99.1%，六个局面的走法、评分与节点数均一致。两批在共享主机不同时间运行。PGO 对照于每步 50 毫秒的开发集 12 对换色对局取得 11 胜、0 和、13 负，全部通过重放审核。采样原始记录和构建日志在本目录保存。

### 学习策略的开发对局

把安静着先验加入上述 AB 搜索后，以相同的 12 对换色发牌进行独立的两引擎实战。固定每步 50 毫秒、每方一个线程，候选为 14 胜、0 和、10 负，胜率 58.33%；按发牌成对重采样的 95% 区间为 50.0% 至 70.83%。这是选择候选使用的开发集。源程序、网络和模型组件的指纹见 [components.sha256](dev-policy-50/components.sha256)，对局见 [games.jsonl](dev-policy-50/games.jsonl)。

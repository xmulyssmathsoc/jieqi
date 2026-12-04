# 机会搜索与暗池后验

两项实验分别修改 AB-JChess 20261127 搜索和评估，共用同一份正式 NNUE。裁判只向行棋方提供公开历史和该方吃暗子时看到的身份。每局双方用 16 MiB 哈希表和一个线程。

## 按期望得分分层的根搜索

官方求解器在一次揭子的各个身份上做浅层估值，然后通常只对剩余张数最多的一种身份做全深搜索。新求解器先把浅层分值换算成胜分概率，考虑按概率排序后所有可能的二分点。选取两组之间方差最大的分点后，在各组中选择最接近组内加权均值的一种身份。对大组代表执行全深搜索，小组代表少搜一层。各组仍保留每种身份的浅层估值，并以组概率乘以代表身份的深浅估值之差作修正。该估计假设同组成员的深浅差值接近。

```sh
python3 opponent/prepare.py
bash arena/build.sh
bash belief/build.sh
```

默认在 Linux x86-64 AVX512 ICL 档构建。可用 `ABJ_TIER=x86-64-bmi2` 在支持 BMI2 的机器上编译。二进制及 NNUE 同目录，输出到 `.cache/belief-build/bin/`。构建选项 `ABJ_SOURCE` 可指向已有的上游源码仓库。脚本固定提交 `26ed809bed760f112455f17126983ed5bf1e51bc`。

## 存活暗子的条件特征

已被吃、身份尚未公开的棋子会留在观察者的未知身份池内。官方程序把未知池中每一枚棋子都计入网络的身份阈值输入和总材料缩放。示例局面里盘面上已无暗子，官方评估从无残余池的 1253 变为残余池含一枚黑车的 982。[实验输出](ghost-probe.log)

设未确定身份总数为 N，其中某种身份有 K 枚，盘上还有 L 枚暗子。给定这些数量并取可交换分布，存活的该种棋子数 X 服从超几何分布。将原始 NNUE 中每一个阈值输入替换为 P(X≥j)，同时按 L/N 折算未知池对材料缩放的贡献。实现缓存每种未知池及暗吃数量对应的输入嵌入修正量，在增量累加器进入非线性网络前应用。额外的非线性推断误差和对手策略透露的信息仍需通过对局检验。当全部暗子死亡，或池中只有同一种棋子时，后验特征有唯一确定值。

```sh
BELIEF_MODEL=posterior bash belief/build.sh
python3 belief/verify.py --candidate .cache/live-urn/bin/abjchess-x86-64-avx512icl \
  --baseline .cache/AB-JChess-20261127/abjchess-android-x86_64 --out belief/verified-invariance.json
```

两项改动在固定 GPLv3 源码上构建，上游源码自带版权及第三方声明。新增 C++ 片段按 GPLv3 或更新版本分发。[上游源码](https://github.com/lxsgx23/AB-JChess/tree/26ed809bed760f112455f17126983ed5bf1e51bc)

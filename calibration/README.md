# 按暗子数量校准揭子结果的效用

官方程序以固定尺度 K=430，将每个可能的揭子结果从搜索分转换为期望得分后取加权平均。本模型使用 AB-JChess 20261127 的 16,384 节点搜索分与公开对局终局结果，按盘面可见暗子数训练六个逻辑函数尺度。和棋标签为 0.5。训练和留出记录按发牌分组。

运行 `python3 calibration/train.py /path/to/jqe/results/formal model/distill/labels/teacher.jsonl calibration/scale.json` 可重训。UCI 程序 `calibration/player.py` 在每次新局面到来时计算暗子数量，更新官方引擎的 ChanceK 参数。底层程序默认来自 `python3 opponent/prepare.py`，评估文件通过 UCI EvalFile 指定。

开发对局使用 40 个独立发牌、交换红黑、双方单线程、16 MiB 哈希和 50 ms 步时。对手使用未修改的官方参数。[拟合数据](scale.json) · [对局](dev-50)

80 局均通过重放，结果为 **38 胜、4 和、38 负**。该组的实际胜率为 47.5%。

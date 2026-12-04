# 教师局面

`teacher-inputs.fen.gz` 是从固定版本公开对局提取的训练与验证局面，采用行棋方的观察视角。文件与特征提取脚本的输入保持逐字节一致。对应的 8,000 条官方搜索标签含最佳着、分数、深度和节点数。[提取与训练代码](../../model/distill) · [教师搜索标签](../../model/distill/labels)

`jqe-formal/` 收录上述局面的原始公开棋谱及比赛清单，包含 6 组、每组 1,000 局。原作者为 Devin O’Keefe，版本固定为 `331a6e612a038c4a04cf980f7b9482910fd50078`，附带原始 MIT 许可证。训练文档命令中的 `/path/to/jqe/results/formal` 可以替换为 `research/data/jqe-formal`。[原始比赛记录](https://github.com/devinokeefe/jieqi/tree/331a6e612a038c4a04cf980f7b9482910fd50078/results/formal)

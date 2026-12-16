# SSW60 视频数据与评测协议

主实验使用 [SSW60 v1.0](https://github.com/visipedia/ssw60) 的 `video_ml`，共 60 个鸟种、5,400 段视频。任务是识别标注画面中的鸟种。每段视频只取 `target_second` 对应的单帧及同片段音轨；模型不接收拍摄位置、时间或物种分布信息。

## 划分与配对

| 集合 | 全部视频 | 有可用音轨 | 仅画面 |
| --- | ---: | ---: | ---: |
| 训练 | 2,766 | 2,607 | 159 |
| 验证 | 696 | 653 | 43 |
| 官方测试 | 1,938 | 1,847 | 91 |

- 仅从官方训练集的 3,462 段视频中划出验证集，完整保留官方测试集。默认以视频资产 ID 分组，将解码后画面或音轨完全相同的片段合组。若分组跨越官方训练和测试边界，流程报错，不移动测试样本。
- `species.csv` 按官方 `taxa.csv` 固定类别编号、学名和物种代码。`media.csv` 记录来源、资产 ID、分组、集合、标签、路径和 SHA-256。同片段的两路输入共享 `pair_id`，不借用其他录音补齐缺失音轨。
- 训练门控时只对训练集做分组交叉验证。来源分组和哈希能识别完全重复的媒体，不能排除所有近重复，也不能证明预训练编码器从未见过测试媒体。

## 评测口径

按 [SSW60 官方规则](https://github.com/visipedia/ssw60#evaluation-procedure)，分类 Top-1 对所有测试视频逐段等权统计。缺失或数字静音的音轨按无可用音轨处理，分类时仅使用画面。对比学习和跨模态检索只使用声画齐全的样本。

发布方的 `reliable_audio` 是算法生成的分组标记，不是声源真值。测试集中 953 段标记为可靠，894 段标记为不可靠，另有 91 段无可用音轨。该标记不用于训练、选型或推理。

音频覆盖存在类别差异：*Accipiter striatus* 在官方训练侧的 64 段视频均无可用音轨，而测试侧 26 段均有音轨。保留全部样本，不使用测试音轨补齐训练类别。

## 使用限制与引用

SSW60 仅限非商业研究。请遵守官方归档内的使用条款。本项目不分发原始媒体、衍生数据或权重；发表成果前须核对致谢及提交副本要求。

数据集引用：Van Horn, G., Qian, R., Wilber, K., Adam, H., Mac Aodha, O., & Belongie, S. (2022). [Exploring Fine-grained Audiovisual Categorization with the SSW60 Dataset](https://arxiv.org/abs/2207.10664). ECCV 2022.

Data provided by the Cornell Lab of Ornithology, with thanks to contributors of the Macaulay Library.

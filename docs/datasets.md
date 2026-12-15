# 数据与评测协议

核查日期：2026-12-15。本文只定义训练标签、来源追踪、配对和评测；不使用地理、季节、栖息地、GPS 或拍摄时间作为模型输入或重排依据。

| 数据集 | 发布者说明和已核查字段 | 在本项目中的用途 |
| --- | --- | --- |
| [MultimodalBirds 1.0](https://zenodo.org/records/17633387) | iNaturalist 2021 图像与 Xeno-canto 音频按学名关联；全量发布标称 130 种、107,359 个样本，Regular 33 种，Tiny 10 种。图像为 128×128，音频为 16 kHz 的 3 秒片段、1.5 秒步长。元数据文档列出 `sci_name`、`ebird_code`、`base_filename`、`for_test`、`subgroup_id`。 | 候选物种级训练集。必须按整个 XC 录音 ID 分组，即使发布方已按子组划分也需要复核；图像需要恢复原始观察或摄影者身份。音频经过 BirdNET 质检，不能把由此测出的 BirdNET 基线视为独立外部评估。先审计来源，再纳入训练。 |
| [Bird-MML v1.0](https://zenodo.org/records/18920487) / [论文预印本](https://arxiv.org/abs/2511.21331) | 150 种、149,681 条图像/音频/文本三元组。照片与 10 秒录音按物种人工对齐，可能复用音频。实际 CSV 包含 `scientific_name`、`taxon_id`（iNat）、`photo_file`、`audio_id`（XC）、`inat_observer_login`、`license_image`、`license_audio_xc`。文本由图像描述、声学元数据和物种摘要合成。 | 候选物种级预训练集，不用于声画同步评估。本项目不用文本，避免物种摘要泄露答案。须对重复录音、重复照片及与其他 iNat/XC 数据源的重叠查重；缺少来源键的行不得混进正式 benchmark。 |
| [SSW60](https://github.com/visipedia/ssw60) / [ECCV 论文](https://arxiv.org/abs/2207.10664) | 60 种；`video_ml` 5,400 段、`audio_ml` 独立录音 3,861 个、`images_nabirds` 和 `images_inat` 是独立照片；`taxa.csv` 给出 `species_code`、`scientific_name`、`inat_taxon_id` 等。视频可能无音轨，或音轨并非目标物种；`reliable_audio` 由算法生成，并非声源真值。 | 官方视频集作为真实同片段评测轨，官方 test 无条件保留。独立录音/照片只通过物种连接，作为第一阶段基线和独立的物种级评测轨，不与视频成绩混报。 |

发布条件：SSW60 仅限非商业研究。本项目依照官方归档内的使用条款做本地实验，不分发原始媒体、衍生数据或权重，也不用于产品。对外发表研究成果前须核对条款的致谢和提交副本要求。MultimodalBirds 发布页标注 CC BY 4.0，仍应保留原始来源及署名信息、核对媒体权利。Bird-MML 的 Zenodo 记录显示 CC BY 4.0，但正文同时注明仅非商业研究，且每份媒体保留原许可；按更严格的研究用途限制处理，不据此对外分发现有或衍生数据。此次只研究三个数据集，没有将两个 Zenodo 数据集的媒体并入 SSW60 实验。

## 发布版元数据实测

只读取两个 Zenodo 发布版本的标签表与必要元数据，不下载这两个数据集的媒体。SSW60 物种表保持固定；以下覆盖数不代表录音、照片或观察记录已经跨库去重。

| 发布版本 | 与 SSW60 的标签交集 | 审计结论 |
| --- | ---: | --- |
| MultimodalBirds 17633387 | 35/60 | CSV 实际有 107,358 行（89,158 段声音、18,200 张图片）。图片行没有学名，必须用同一发布版经过校验的 `label_mapping.csv` 将代码映射到学名；表中无原始观察或摄影者分组字段。 |
| Bird-MML 18920487 | 60/60 | 官方 150 种标签表与 SSW60 的这 60 条学名、物种代码均一致。独立的 `xeno_canto_names` 字段有异名，例如 `Leuconotopicus villosus` 对应发布表中的 `Dryobates villosus`，保留原字段，不按字符串近似度扩展映射。 |

**不能直接用 MultimodalBirds 的发布方划分评估泛化。** 按原始 XC 录音 ID 而不是切片或 `subgroup_id` 分组，5,818 个录音中有 2,254 个同时出现在发布方 train/test；13,414 段发布方测试音频中有 12,209 段（91.0%）来自训练集已经出现的录音。本项目的候选补充音频划分固定种子 42，先按学名分层，再按整段录音分组，得出 train/val/test 分别为 4,062 / 878 / 878 个录音。录音少于三个的 `Larus californicus` 仅保留在候选训练集。这个划分是元数据验证结果，不是本项目已训练模型的实验划分；图像分组和跨库重复尚需进一步审计。

复查命令见[复现步骤](reproduce.md)，本地输出为 `runs/source-audit/metadata.json`。

## 标签、配对与泄漏检查

- 闭集基准以 SSW60 发布快照的学名为主键、`species_code` 作可追溯交叉校验；`class_id` 是单次实验的连续索引，由版本化的 `species.csv` 固定。跨源时仅接受标准化后精确学名或人工批准、说明版本和来源的一对一别名；汇总不明名称或版本冲突，不按俗名、相似字符串或 model label 下标猜测。需要拆分/合并的物种先剔除。
- `media.csv` 每行一个模态资产，记录可信来源、原始 ID、分组、集合、学名、相对路径和 SHA-256。真实配对才填写 `pair_id`，同一视频的两种模态共享 `asset_id`、`group_id` 和 `split`。物种级关联只在同一集合内按学名完成，不写成真实配对，不把配对关系当成同步或同一个体的证据。
- 整段录音的所有裁片、原视频的所有帧和音轨、一次观察或同批次照片必须在同一个集合。跨源补充先用共享原生 ID 与内容哈希查重；需要处理变码或裁剪时增加图像感知哈希/音频指纹复核，不能把字节相等检查当作近重复检查。
- 独立文件试验使用[固定版本的 SSW60 独立媒体镜像](https://huggingface.co/datasets/nik1995/ssw60_audio_image/tree/453efd1eb3d933565e23e657ab70502360acd632)，校验各 Parquet 的 SHA-256。镜像没有完整的 iNat 观察/批次 ID，用规范化的图像署名者作保守分组代理，移除缺少署名者的图像；音频使用 Macaulay 原录音 asset ID。保留官方 test 的来源归属，丢弃与 test 同组的非 test 条目，再按组选择 val。代理数据不能证明所有重新编码或混用署名的近重复均已去除。样本依据预先给定的各集合覆盖阈值和官方类别顺序选择，不按 baseline 表现选种。
- 比较 A/B/C/D 时，**同一轨、同一批测试项**分别喂入图像、音频、两者。项目应同时报告真实同片段轨和物种级轨；后者不代表真实应用融合收益。音频质量分层另外报告，保留缺失与不可靠的区别。
- 预训练集可能包含 iNat 或 XC 生态中的相同媒体。按项目来源键和哈希审计可控制本项目的 train/val/test 泄漏，无法证明预训练从未见过测试项；禁止称为严格的预训练域外评测。

## 官方视频轨的评测口径

- 校验并解包的 v1.0 官方发行版共 5,400 段视频；原始切分为 3,462 段 `train` 和 1,938 段 `test`，两边均覆盖 60 个物种。验证集仅从官方 `train` 划出，测试分母保持 1,938 段。完整解码后，测试集有 1,847 段具有可用音轨、91 段需要回退到画面，配对子集仍覆盖 60 类。
- 逐条核对官方 `taxa.csv` 和独立图像／录音实验的 `species.csv`：两轨的 60 个类别编号、学名和物种代码完全一致。类别相同不等于测试媒体或配对语义相同，成绩仍分开报告。
- 按 [SSW60 官方规则](https://github.com/visipedia/ssw60#evaluation-procedure)，主指标是 `video_ml.csv` 中每一条 `test` 视频的 Top‑1，逐片段等权。图像基线和联合模型使用这一完整分母；联合模型遇到缺失或数字静音的音轨时仅用画面。A/B/C/D 的直接对照另列，四组使用完全相同的有声画配对子集。
- 图像取发布方标注的 `target_second` 对应单帧，音频取同一片段的音轨；`target_second` 是片段内取帧偏移，不是拍摄时间，也不作为分类特征。这是固定单帧识别实验，不评价模型能否从未定位的长视频里自动找到目标鸟。`reliable_audio` 只用于分层报告，不用来筛除官方测试视频或重排预测。

数据集引用：Van Horn, G., Qian, R., Wilber, K., Adam, H., Mac Aodha, O., & Belongie, S. (2022). [Exploring Fine-grained Audiovisual Categorization with the SSW60 Dataset](https://arxiv.org/abs/2207.10664). ECCV 2022.

Data provided by the Cornell Lab of Ornithology, with thanks to contributors of the Macaulay Library.

## 第一阶段验证口径

两路冻结：BioCLIP 2 ViT-L/14 使用官方 224px 预处理并提取 768 维；BirdNET 3.0 使用官方 3.0.1 权重（已验证 PyTorch 后端；代码也支持 ONNX），读入 mono/32 kHz 的 3 秒窗口，做录音级池化得到 1280 维。解码转换使用浮点幅值尺度；当前基线不做额外增益或响度归一化，以便明确复现并保留原始信噪比。两个独立线性探针只训练 train，在 val 选择正则强度，再一次报告 test 的 Top-1、Top-5、Macro F1 和每种召回率。先验证真实媒体的两路基线，再加入对齐和融合。

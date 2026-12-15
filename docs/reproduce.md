# 复现实验

以下命令在项目根目录运行，使用 Windows PowerShell、Python 3.12、uv 和 curl。示例以 CPU 版 PyTorch 安装，有匹配 CUDA 环境时可以改用 CUDA 版 PyTorch，并对图像提取使用 `--device cuda`。

## 1. 准备环境和模型

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
$py = ".venv/Scripts/python.exe"
& $py -m birdvision.fetch bioclip
& $py -m birdvision.fetch birdnet
$env:BIRDNET_APP_DATA = (Join-Path (Get-Location) ".cache/birdnet")
```

## 2. 12 类验证：分别跑通图片和鸟鸣

```powershell
& $py -m birdvision.fetch ssw60-first
$data = "data/ssw60-pilot12"
$run = "runs/ssw60-pilot12"
& $py -m birdvision.ssw_species .cache/ssw60 $data --first-shards
& $py -m birdvision.encode $data image "$run/image.npz" --bioclip .cache/models/bioclip-2 --device auto
& $py -m birdvision.encode $data audio "$run/audio.npz" --audio-backend pt
& $py -m birdvision.baseline $data image "$run/image.npz" "$run/A"
& $py -m birdvision.baseline $data audio "$run/audio.npz" "$run/B"
& $py -m birdvision.align $data "$run/image.npz" "$run/audio.npz" "$run/alignment" --track species
```

## 3. 60 类主实验：对齐、融合、压力测试

测试集每类 6 对；A/B/C/D 使用相同测试项。报告含模型选择、逐类召回率、模态缺失和配对区间。

```powershell
& $py -m birdvision.fetch ssw60-all
$data = "data/ssw60-standalone60"
$run = "runs/ssw60-standalone60"
& $py -m birdvision.ssw_species .cache/ssw60 $data --classes 60
& $py -m birdvision.encode $data image "$run/image.npz" --bioclip .cache/models/bioclip-2 --device auto --chunk 16
& $py -m birdvision.encode $data audio "$run/audio.npz" --audio-backend pt --workers 5 --audio-batch-size 4 --chunk 1560
& $py -m birdvision.align $data "$run/image.npz" "$run/audio.npz" "$run/alignment" --track species
& $py -m birdvision.benchmark $data "$run/image.npz" "$run/audio.npz" "$run/alignment/projection.pt" "$run/benchmark" --track species
$model = "$run/benchmark/D_cross_attention.pt"
& $py -m birdvision.stress $data "$run/image.npz" "$run/audio.npz" $model "$run/benchmark/stress_audio.json" --modality audio
& $py -m birdvision.stress $data "$run/image.npz" "$run/audio.npz" $model "$run/benchmark/stress_image.json" --modality image --bioclip .cache/models/bioclip-2
& $py -m birdvision.predict $model --image bird.jpg --audio call.wav --bioclip .cache/models/bioclip-2
```

若想比较响度预处理，可给音频提取命令加 `--audio-rms-dbfs -24`，另存特征并重跑模型。默认实验保留原振幅关系，不额外加增益。

另可将同一测试集的录音有意换成其他物种，复现两路线索冲突实验，并为该检查点生成可选提示阈值：

```powershell
$consistency = "$run/benchmark/conflicting_audio.json"
& $py -m birdvision.conflict $data "$run/image.npz" "$run/audio.npz" $model $consistency
& $py -m birdvision.predict $model --image bird.jpg --audio call.wav --bioclip .cache/models/bioclip-2 --consistency-report $consistency
```

## 4. 官方 SSW60 视频独立评测

官方原始包约 33.36 GB，解包和生成帧/音轨需要额外磁盘。并行下载会保留进度；中断后用相同块大小重跑。解包命令校验发行包并仅提取视频、标签和顶层文档；继续前请阅读解出的 Terms of Use。

```powershell
& $py -m birdvision.ssw_download .cache/ssw60.tar.gz --workers 8 --chunk-mib 64
& $py -m birdvision.ssw_extract .cache/ssw60.tar.gz .cache/ssw60-official
$data = "data/ssw60-video"
$run = "runs/ssw60-video"
& $py -m birdvision.ssw_video .cache/ssw60-official $data --workers 6
& $py -m birdvision.encode $data image "$run/image.npz" --bioclip .cache/models/bioclip-2 --device auto --chunk 16
& $py -m birdvision.encode $data audio "$run/audio.npz" --audio-backend pt --workers 5 --audio-batch-size 4 --chunk 5400
& $py -m birdvision.align $data "$run/image.npz" "$run/audio.npz" "$run/alignment" --track instance
& $py -m birdvision.benchmark $data "$run/image.npz" "$run/audio.npz" "$run/alignment/projection.pt" "$run/benchmark" --track instance
```

完整视频测试会另外报告无有效音轨时回退到图像的结果。A/B/C/D 的直接对照仍固定在都有两种输入的子集。解码后先把共享完全相同画面或音轨的片段合到同一组，再从官方 `train` 选验证集；不删重复片段，不移动官方 `test`，若内容分组跨官方 `train/test` 则报错。可用 `--capture-groups` 补充已知拍摄批次；无此元数据时，使用资产编号与精确内容哈希作为验证集分组代理。

完整包校验、解包并阅读使用条款后，也可用一条命令按阶段执行。它先逐条核对视频的官方集合和两种模态的物种标签，输出 `coverage.json`（全视频、成对、回退到图像的分母及类别覆盖），然后提取特征、分别运行独立 A/B 基线，再进入对齐、融合和结果复算：

```powershell
& $py -m birdvision.run_ssw60_video .cache/ssw60-official data/ssw60-video runs/ssw60-video --research-terms-reviewed
```

首次准备要求输出目录为空。可用 `--through-stage prepare` 先看覆盖；准备完成后用 `--from-stage encode` 继续，或从已满足先决条件的 `baselines`、`align`、`benchmark`、`verify` 阶段恢复。未核验的发行包不会启动实验。缺少可用音轨的测试视频仍全部计入官方全量结果，模型仅用画面预测。某类在配对子集完全没有测试项时，配对指标将它记为样本量 0、召回率为空。

对齐只用真实声画配对；分类训练则使用该片段实际有的输入。图像基线 A 和融合模型 C/D 可从无音轨的训练片段学习，音频基线 B 只用真实音轨。SSW60 的 *Accipiter striatus* 在官方训练侧 64 段均无可用音轨，但 26 段测试视频均有音轨：保留该类及其全部测试项，B 不会把未训练过的类别列为候选。融合选型和温度校准只看验证集；只用图像时可用全部验证片段，其余模式只用有声画的验证片段。

显存不足时，可加 `--image-batch-size 4` 减少 BioCLIP 每次处理的图片数（默认 16），不减少样本或影响 BirdNET 批大小。若仍无法使用 GPU，可用 `--device cpu` 运行图像编码。

## 5. 核查补充数据集

用第 3 步生成的 SSW60 60 类学名表进行对照。只下载 Bird-MML 标签表和 MultimodalBirds 压缩包里约 2.2 MB 的元数据区间，不下载补充数据集的媒体。

```powershell
& $py -m birdvision.source_audit data/ssw60-standalone60/species.csv runs/source-audit/metadata.json
```

## 本地检查

不重新训练也可以核对检查点和分数。下面的物种级命令从保存的权重重算检索、验证集选型、各输入模式与测试比较，并校验派生媒体哈希：

```powershell
$data = "data/ssw60-standalone60"
$run = "runs/ssw60-standalone60"
& $py -m birdvision.verify_run $data "$run/image.npz" "$run/audio.npz" "$run/alignment" "$run/benchmark" --track species --check-media --output "$run/replay.json"
```

对真实同片段轨，改用第 4 步的 `$data`、`$run`，并替换为 `--track instance --official-raw .cache/ssw60-official`。它另外核对官方测试清单和完整测试分母，不接受小样本试跑冒充官方结果。

```powershell
& $py -m unittest discover -s tests -v
```

查看 [实验报告](results.md) 与 [数据协议](datasets.md)。

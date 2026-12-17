# 复现 SSW60 视频实验

在仓库根目录用 Windows PowerShell 运行。首次复现依次完成下列步骤；已有视频特征和基准结果时，直接从第 3 步开始。只需核对现有结果时，运行第 3 步的 `--stage verify` 命令即可。

## 1. 准备环境和模型

需要 Python 3.12、uv 和 curl。以下安装 CPU 版 PyTorch；如需 GPU 提取图像特征，请改用与本机 CUDA 环境匹配的版本。

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
$py = ".venv/Scripts/python.exe"
& $py -m birdvision.fetch bioclip
& $py -m birdvision.fetch birdnet
$env:BIRDNET_APP_DATA = (Join-Path (Get-Location) ".cache/birdnet")
```

## 2. 准备官方视频与基准模型

[SSW60](datasets.md) 原始包约 33.36 GB，解包和生成帧、音轨还需要额外空间。下载中断后可用相同参数继续。

```powershell
& $py -m birdvision.ssw_download .cache/ssw60.tar.gz --workers 8 --chunk-mib 64
& $py -m birdvision.ssw_extract .cache/ssw60.tar.gz .cache/ssw60-official
```

解包后先阅读归档中的 Terms of Use，确认符合非商业研究要求后再运行：

```powershell
& $py -m birdvision.run_ssw60_video .cache/ssw60-official data/ssw60-video runs/ssw60-video --research-terms-reviewed
```

该命令校验官方划分、提取特征、训练基准并复算。首次运行要求数据和结果目录为空；中断后可用 `--from-stage` 从满足前置条件的阶段继续：`encode`、`baselines`、`align`、`benchmark` 或 `verify`。显存不足时可加 `--image-batch-size 4` 或 `--device cpu`。

## 3. 联合训练与门控评测

主实验读取官方目录、派生清单以及 `runs/ssw60-video/` 中的 `image.npz`、`audio.npz`、`benchmark/metrics.json` 和 `benchmark/probe_A.npz`，不重新编码。用以下命令完成训练、评测和复算：

```powershell
$py = ".venv/Scripts/python.exe"
& $py -m birdvision.joint
```

可用 `--dataset`、`--raw`、`--run` 和 `--output` 指定清单、官方数据、视频基准和新输出目录。默认结果位于 `runs/ssw60-video-joint/`。以下是分阶段运行的等价方式：

```powershell
& $py -m birdvision.joint --stage train
& $py -m birdvision.joint --stage evaluate
& $py -m birdvision.joint --stage verify
```

- `train`：每种子训练一组全量模型和五组折外模型，每组共享一次对齐初始化。按组保存 `training.json`、`ce.pt` 和 `joint.pt`，包括划分索引、权重哈希、各轮损失和验证分。已完成组在配置、特征及权重校验通过后跳过；修改配置或需要重训时指定新的输出目录。
- `evaluate`：从折外预测拟合门控，验证集选择 JS 阈值；保存每个种子的策略报告、`metrics.json` 和跨种子 `summary.json`。按种子运行可加 `--seed 42`（或 43、44）；单种子不生成跨种子汇总，汇总需省略此参数重跑评测和复算。
- `verify`：只读重载各折及正式检查点，核对验证指标、温度、门控拟合、测试结果和配对区间。不重训分类模型，不重新解码媒体。

补充推理对照（图 13）需在三个种子的主实验完成后单独运行：

```powershell
& $py -m birdvision.joint --stage ablate
& $py scripts/readme_figures.py --joint-only
```

`ablate` 从已保存的联合训练权重复算仅图像、全局固定权重和逐段门控三种预测，输出 `ablation.json`，不修改主实验报告。绘图脚本读取 `summary.json` 生成图 9、11、12；存在 `ablation.json` 时同时生成图 13。分种子数值和统计方法见[详细报告](joint.md)。

## 4. 加载检查点推理

将输入文件替换为本地图片或录音。使用 `full` 下的模型，不能用 `fold0` 等折外检查点替代。策略文件仅适配对应种子及训练方式的模型。

```powershell
$env:BIRDNET_APP_DATA = (Join-Path (Get-Location) ".cache/birdnet")
$job = "runs/ssw60-video-joint/42"
& $py -m birdvision.predict "$job/full/joint.pt" --image bird.jpg --audio call.wav --bioclip .cache/models/bioclip-2 --reliability-report "$job/joint_gate.json"
& $py -m birdvision.predict "$job/full/ce.pt" --image bird.jpg --audio call.wav --bioclip .cache/models/bioclip-2 --reliability-report "$job/ce_js.json"
```

运行自动化测试：`& $py -m unittest discover -s tests -v`。

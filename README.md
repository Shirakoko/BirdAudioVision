# BirdAudioVision

用鸟类照片和鸟鸣音频做物种识别的研究项目。图像由 BioCLIP 2 ViT-L/14 编码，音频由 BirdNET 3.0 编码。不用 GPS、拍摄时间、季节或地理信息参与预测。

目前已跑通两路真实样本的 Embedding 提取和独立分类基线，并在物种级配对样本上验证了跨模态对齐。联合分类、融合方法对照及 SSW60 真实同片段评测仍在研究中。物种级配对不等于同一只鸟或同一次录制。

## 复现单模态基线

使用 Python 3.12、uv 和 curl。以下是 CPU 版 PowerShell 命令；如果环境已安装匹配的 CUDA 版 PyTorch，可将图像提取的 `--device cpu` 改成 `--device cuda`。

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
$py = ".venv/Scripts/python.exe"
& $py -m birdvision.fetch bioclip
& $py -m birdvision.fetch birdnet
& $py -m birdvision.fetch ssw60-first
& $py -m birdvision.ssw_species .cache/ssw60 data/ssw60-pilot12 --first-shards
$env:BIRDNET_APP_DATA = (Join-Path (Get-Location) ".cache/birdnet")
& $py -m birdvision.encode data/ssw60-pilot12 image runs/ssw60-pilot12/image.npz --bioclip .cache/models/bioclip-2 --device cpu
& $py -m birdvision.encode data/ssw60-pilot12 audio runs/ssw60-pilot12/audio.npz --audio-backend pt
& $py -m birdvision.baseline data/ssw60-pilot12 image runs/ssw60-pilot12/image.npz runs/ssw60-pilot12/A
& $py -m birdvision.baseline data/ssw60-pilot12 audio runs/ssw60-pilot12/audio.npz runs/ssw60-pilot12/B
& $py -m birdvision.align data/ssw60-pilot12 runs/ssw60-pilot12/image.npz runs/ssw60-pilot12/audio.npz runs/ssw60-pilot12/alignment --track species
```

数据口径、分组切分和使用条件见 [数据与评测协议](docs/datasets.md)。仓库不分发数据集、模型权重或实验缓存。

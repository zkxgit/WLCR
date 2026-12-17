# Weather-Guided Local Candidate Retention for Fog Segmentation

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-orange)
![SegFormer](https://img.shields.io/badge/SegFormer-B0-green)

**全局气象引导的局部雾候选保留方法（WLCR）**

> **摘要**　冻结的 SegFormer-B0 提供初始雾候选区域。局部分支将缩小的 RGB 和雾与背景的分数差拼接，经 1×1 投影和两层 Haar 小波提取上下文。视觉头估计候选保留分数，响应头让同一气象条件在不同位置产生正负方向的调制。第二阶段加入真雾与背景保护损失，约束气象干预对视觉分支正确判别的破坏。

## Table of Contents

- [安装](#installation)
- [数据与权重](#data)
- [使用方法](#usage) · [训练](#training) · [验证](#evaluation) · [图片推理](#inference)
- [网络与损失](#architecture)
- [引用](#citation) · [许可](#license)

## Installation

使用下方命令克隆仓库，或下载 ZIP 并进入解压后的 WLCR-main 目录，跳过前两行。推荐 Python 3.10 或 3.11。CPU 可直接运行，使用 NVIDIA 显卡时请先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装匹配驱动的版本。

```bash
git clone https://github.com/zkxgit/WLCR.git
cd WLCR
python -m venv .venv
```

Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1`，Linux 使用 `source .venv/bin/activate`。激活后运行以下命令。

```bash
python -m pip install -r requirements.txt
python scripts/demo.py runs/demo01
```

样例在 CPU 上生成 8 条合成缓存，两阶段各运行 2 轮，最后评估 2 条样例。查看 `runs/demo01/val/metrics.json`。这一步用于检查安装与运行流程。下方所有输出目录都应使用新路径，重复运行请更换目录名。

## Data

源码包不含私有数据、预训练权重或气象拟合参数。两种数据入口任选其一。

### A. 原始图像与掩膜

```text
data/
├── manifest.csv
├── images/001.jpg
└── masks/001.png
weights/
└── rgb/
    ├── config.json
    └── model.safetensors
```

使用 [清单示例](dataset/manifest.example.csv)。图像与掩膜尺寸一致，文件路径相对 data 目录。单通道或索引 PNG 的像素值 0 表示背景，1 表示雾，255 表示忽略。白色 255 前景需先转为 1。图像按比例缩放后居中填充到 512×512，标签填充为 255。骨干目录使用 Hugging Face `save_pretrained` 格式，需已完成背景 0、雾 1 的二分类训练。

### B. 折外预测缓存（原实验训练方式）

```text
cache/
├── manifest.csv       # image_id,split
├── r.npy              # [N,2,128,128] RGB 骨干原始 logits
├── f.npy              # [N,3,128,128] 归一化后双线性缩小的 RGB
└── y.npy              # [N,512,512] 标签
scores.csv             # image_id,split,score_centered_logit,valid
```

三个数组严格按清单行顺序排列。训练集使用按天气过程交叉拟合的折外预测和折外气象分数，验证集使用完整训练集拟合的模型。缓存模式无需加载 RGB 骨干。直接图像模式复用一个冻结骨干，适用于自有数据部署。复现折外训练时选 B。

### 气象分数

每张图唯一的 `image_id` 对应一个中心化对数几率，写入清单或用 `--scores` 指定独立 CSV。独立表优先，必须覆盖所选划分。有效标志 `valid=0` 表示缺测，退回视觉分数。气象训练至少需要有效候选上的非零气象分数。七维观测已备齐时，可使用 [weather_score](model/weather.py) 计算分数。输入顺序为相对湿度、露点、温露差、风速、风向正弦、风向余弦和站点气压。

```python
from model import weather_score

# weather 为 [B,7] 张量，observed 为 [B,1] 有效标志
# state 由训练折提供，含 mean、scale、coef、intercept 和 score_center
s = weather_score(weather, state, observed)
```

## Usage

### Training

一条命令依次执行视觉训练、气象训练及验证。下列两条命令分别对应上面的 A 与 B。

```bash
python scripts/pipeline.py --data data --backbone weights/rgb --run runs/images01 --epochs 100 --batch-size 2
python scripts/pipeline.py --data cache --cache --scores scores.csv --run runs/oof01 --epochs 100 --batch-size 2
```

也可分阶段运行。第一阶段训练共享投影、小波上下文和视觉头，第二阶段只训练气象响应头。

```bash
python train.py --stage visual --data cache --cache --scores scores.csv --output runs/visual --epochs 100 --batch-size 2 --seed 7
python train.py --stage weather --data cache --cache --scores scores.csv --visual runs/visual/checkpoint__epoch-0100.pt --output runs/weather --epochs 100 --batch-size 2 --seed 7
```

默认 AdamW，学习率 0.00006，权重衰减 0.01，前 5% 步预热，随后线性衰减。默认每 10 轮和最后一轮保存一次。每个阶段生成 `config.json`、`history.jsonl`、`checkpoint__epoch-NNNN.pt`。检查点保存候选头、优化器、调度器和采样器状态。骨干单独管理。使用 `python train.py --help` 查看选项。流水线脚本接受训练、验证共用的参数，单独设置学习率等请使用 train.py。

断点恢复示例。使用本项目同阶段检查点，保持原始数据路径、总轮数和超参数，输出写入新目录。需要逐值核对时请保持设备和运行环境一致，CPU 与 GPU 运算可能存在浮点差异。

```bash
python train.py --stage weather --data cache --cache --scores scores.csv --resume runs/weather/checkpoint__epoch-0050.pt --epochs 100 --output runs/weather-resumed
```

### Evaluation

```bash
python validate.py --data cache --cache --scores scores.csv --checkpoint runs/weather/checkpoint__epoch-0100.pt --output runs/val
python validate.py --data cache --cache --scores scores.csv --checkpoint runs/weather/checkpoint__epoch-0100.pt --visual-only --output runs/val-visual
python validate.py --data data --backbone weights/rgb --checkpoint runs/images01/weather/checkpoint__epoch-0100.pt --output runs/val-images
```

默认 `--split val`，有标注测试集可指定 `--split test`。以 `--subset retained85.csv` 单独评估冻结子集，接受 image_id 列并排除 decision 为 exclude_confirmed_negative 的行。相同权重加 `--visual-only` 可关闭气象干预。

- `metrics.json` 汇总有效像素上的雾 IoU、Dice、精确率、召回率、正图完全拒绝率与空图报警率。分母为零时输出 null。
- `per_image.csv` 保留图像 ID、有效像素、负图标记、预测与标注雾像素、TP、FP 和 FN。报警档位为至少 1 像素及有效区域占比 ≥0.1%、0.5%、1%、2%、5%。

### Inference

单图使用中心化分数，目录使用按文件名（含扩展名）匹配的 CSV。示例 0.35 仅用于展示参数写法。无气象时改用 `--visual-only`。

```bash
python test.py --input data/images/001.jpg --backbone weights/rgb --checkpoint runs/images01/weather/checkpoint__epoch-0100.pt --score 0.35 --output runs/single
python test.py --input data/images --backbone weights/rgb --checkpoint runs/images01/weather/checkpoint__epoch-0100.pt --scores data/manifest.csv --output runs/batch
```

输出原图尺寸的 `*.mask.png` 与 `predictions.csv`。掩膜保存类别编号 0 和 1，普通图片查看器中两类均接近黑色。可用 `--device cpu` 或 `--device cuda:0` 显式选择设备。

## Architecture

从 `scripts/demo.py` 运行合成样例，通过 `scripts/pipeline.py` 串联两阶段训练和验证。单独调整训练参数时使用 `train.py`，带标签的评估使用 `validate.py`，无标签图片推理使用 `test.py`。

| 文件 | 作用 |
| --- | --- |
| [model/network.py](model/network.py) | 冻结 SegFormer-B0 与组合网络 |
| [model/retention.py](model/retention.py) | 候选选择、视觉残差、有符号空间响应与阶段冻结 |
| [model/haar.py](model/haar.py) | 两层 Haar 分解、子带深度卷积和重建 |
| [model/weather.py](model/weather.py) | 固定七维气象评分 |
| [generate_loss.py](generate_loss.py) | 候选 BCE、真雾与背景保护 |
| [dataset/fog.py](dataset/fog.py) | 原图和折外缓存数据加载 |
| [metric.py](metric.py) | 像素指标和图像级面积报警统计 |

令 m 为雾与背景 logits 之差。仅在 m > 0 的位置计算保留决策。视觉分数 v = m + δv，气象干预后的分数 k = v + s · tanh(r)。候选外沿用 RGB 输出。两项保护损失分别对视觉判对的真雾和背景计算，仅惩罚气象介入后增加的交叉熵，各自权重为 0.1。

## Citation

骨干参考 [SegFormer](https://arxiv.org/abs/2105.15203)，多尺度小波分支参考 [WTConv](https://github.com/BGU-CS-VIL/WTConv)。项目组织参考 [Pixel-Wise-Visibility](https://github.com/HexaWarriorW/Pixel-Wise-Visibility)。

## License

下列许可适用于 WTConv 引用部分。项目其余代码的发布许可由作者指定。

```text
MIT License

Copyright (c) 2024 Shahaf Finder, Roy Amoyal, Eran Treister, Oren Freifeld

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

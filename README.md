# 当代人工智能实验三：CIFAR-10 图像分类

姓名：王亦昕  学号：10245000462

- 课程仓库：https://github.com/ArchyixWang/contemporary-artificial-intelligence
- 实验三分支：https://github.com/ArchyixWang/contemporary-artificial-intelligence/tree/experiment-3

## 内容

- `cifarlab/`：数据、模型、训练、Grad-CAM 与绘图代码。
- `run_cifar.py`：一次训练 baseline、improved 与 ResNet-18 三组模型。
- `outputs/`：训练曲线、混淆矩阵、每类准确率、误分类样例、Grad-CAM 和 JSON 指标。
- `tests/`：数据划分与模型前向测试。

## 环境与运行

推荐 Python 3.10+，CUDA 可选。进入本目录后：

```bash
python -m pip install -r requirements.txt
python run_cifar.py --model all
python -m pytest -q
```

数据从 HuggingFace 的 `uoft-cs/cifar10` 镜像读取，首次运行会缓存为 `data/*.npy`（约 180 MB，不进入提交包）。训练集/验证集按类别分层划分为 45,000/5,000，官方测试集 10,000 张只在最终评估使用。随机种子固定为 42。

三组设置：

| 模型 | 关键设置 |
| --- | --- |
| baseline | 3 个卷积块、无 BN/Dropout、无增强、8 epochs |
| improved | 同拓扑 + BN/Dropout + RandomCrop/Flip/ColorJitter/Erasing + label smoothing + cosine，12 epochs |
| resnet18 | ImageNet 预训练 ResNet-18 适配 32×32，5 epochs 微调 |

## 主要结果

| 模型 | Test Acc. | Val Acc. | 参数量 | 训练时间 |
| --- | --- | --- | --- | --- |
| Baseline CNN | 72.47% | 73.38% | 0.29 M | 2.5 min |
| Improved CNN | 83.72% | 84.16% | 0.29 M | 16.0 min |
| ResNet-18 (pretrained) | 93.28% | 93.80% | 11.17 M | 4.8 min |

Improved 与 Baseline 参数量几乎相同，提升来自数据增强、BatchNorm/Dropout、label smoothing 和 cosine 调度。完整曲线、混淆矩阵与 Grad-CAM 见 `outputs/`。

## 复现输出

`outputs/summary.json` 给出三组模型的测试准确率、参数量与训练时间；每个子目录包含 `history.json`、`metrics.json`、`confusion_matrix.png`、`per_class_acc.png`、`misclassified.png` 和 `gradcam.png`。
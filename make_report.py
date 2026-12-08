"""Build the compact (<=5 page) CIFAR-10 report from experiment outputs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
REPORT = ROOT / "report"
REPO = "https://github.com/ArchyixWang/contemporary-artificial-intelligence"
BRANCH = f"{REPO}/tree/experiment-3"


def load(name: str) -> dict:
    return json.loads((OUT / name / "metrics.json").read_text(encoding="utf-8"))


def main() -> None:
    REPORT.mkdir(exist_ok=True)
    summary = {row["model"]: row for row in json.loads((OUT / "summary.json").read_text(encoding="utf-8"))}
    metrics = {name: load(name) for name in summary}
    rows = []
    labels = {"baseline": "Baseline CNN", "improved": "Improved CNN", "resnet18": "ResNet-18 (pretrained)"}
    for name in ("baseline", "improved", "resnet18"):
        row = summary[name]
        rows.append(
            f"{labels[name]} & {row['test_acc']*100:.2f} & {row['val_acc']*100:.2f} & "
            f"{row['parameters']/1e6:.2f} & {row['train_seconds']/60:.1f} & {row['best_epoch']} \\\\"
        )
    table_rows = "\n".join(rows)
    best = summary["improved"]
    baseline = summary["baseline"]
    resnet = summary["resnet18"]
    gain = (best["test_acc"] - baseline["test_acc"]) * 100
    resnet_gain = (resnet["test_acc"] - best["test_acc"]) * 100
    weak = sorted(metrics["improved"]["per_class_acc"].items(), key=lambda item: item[1])[:3]
    weak_text = "、".join(f"{name} ({value*100:.1f}\\%)" for name, value in weak)
    errors = metrics["improved"]["misclassified"][:4]
    error_text = "；".join(
        f"{item['true']}→{item['pred']} ({item['confidence']:.2f})" for item in errors
    )

    tex = rf"""\documentclass[UTF8,a4paper,10pt,fontset=fandol]{{ctexart}}
\usepackage{{fontspec}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{float}}
\usepackage{{geometry}}
\usepackage{{setspace}}
\usepackage{{hyperref}}
\usepackage{{xcolor}}
\usepackage{{caption}}
\geometry{{a4paper,left=1.55cm,right=1.35cm,top=1.8cm,bottom=1.7cm}}
\setmainfont{{TeX Gyre Termes}}
\AtBeginDocument{{\zihao{{-4}}}}
\setstretch{{1.05}}
\setlength{{\parindent}}{{2em}}
\setlength{{\parskip}}{{0pt}}
\ctexset{{section={{format=\heiti\zihao{{4}},beforeskip=1.2ex,afterskip=.6ex}},subsection={{format=\heiti\zihao{{-4}},beforeskip=.8ex,afterskip=.3ex}}}}
\captionsetup{{font=small,labelfont=bf,labelsep=quad}}
\hypersetup{{colorlinks=true,urlcolor=blue,linkcolor=black}}
\pagestyle{{plain}}
\begin{{document}}
\begin{{center}}
\small 课程仓库：\href{{{REPO}}}{{{REPO}}}\quad 实验三分支：\href{{{BRANCH}}}{{{BRANCH}}}
\end{{center}}
\begin{{center}}
{{\heiti\zihao{{2}} 当代人工智能实验三：CIFAR-10 图像分类}}

\vspace{{0.25cm}}
王亦昕\quad 10245000462
\end{{center}}

\section{{实验目的}}
本实验在 CIFAR-10 上完成一个完整的图像分类流程：自行划分训练/验证集、训练 CNN、用验证集选择模型、只在最后评估测试集，并结合混淆矩阵、误分类样本和 Grad-CAM 解释模型行为。对照三组设置：无正则化的 Baseline、加入数据增强与正则化的 Improved CNN，以及 ImageNet 预训练 ResNet-18 微调。

\section{{实验环境}}
Windows 11；Python 3.12；PyTorch 2.11.0+cu128；torchvision 0.26.0；NVIDIA RTX 4060 Laptop 8 GB。所有实验固定随机种子 42，使用混合精度训练。数据来自 HuggingFace 的 \texttt{{uoft-cs/cifar10}} 镜像，首次运行缓存为本地 uint8 数组。随机种子只控制划分、初始化和增强；测试集不参与任何调参。

\section{{数据与预处理}}
CIFAR-10 共 60,000 张 32$\times$32 RGB 图像、10 类。官方训练集 50,000 张按类别分层划为 45,000 训练、5,000 验证，官方测试集 10,000 张仅用于最终评估。像素先缩放到 $[0,1]$，再按通道均值 $(0.4914,0.4822,0.4465)$ 与标准差 $(0.2470,0.2435,0.2616)$ 归一化。
Baseline 只做 ToTensor+Normalize；Improved 使用 RandomCrop(32, padding=4)、水平翻转、ColorJitter、RandomErasing(p=0.2)，并配合 Dropout、BatchNorm 与 label smoothing。划分函数保证验证集每个类别约 500 张，避免因随机切分造成类别比例偏移。

\section{{模型与训练策略}}
\subsection{{三个模型}}
Baseline 由 3 个卷积块组成，每块为两层 $3\times3$ 卷积 + ReLU + $2\times2$ 最大池化，通道数为 32/64/128，最后全局平均池化并接线性分类器，参数量约 0.29 M。Improved 保持相同拓扑与通道数，在卷积后加入 BatchNorm、在块间加入 Dropout，并扩大分类头；它的参数量与 Baseline 基本一致，差异主要来自正则化和训练策略。ResNet-18 将首层改为 $3\times3$、stride 1，去掉 maxpool，以适配 32$\times$32 输入，并从 ImageNet 权重微调。

\subsection{{优化目标}}
分类损失采用带 label smoothing 的交叉熵：
\begin{{equation}}
\mathcal{{L}}=-\frac{{1}}{{N}}\sum_{{i=1}}^{{N}}\sum_{{c=1}}^{{10}}\tilde y_{{i,c}}\log p_\theta(c\mid x_i),
\qquad \tilde y_{{i,c}}=(1-\epsilon)y_{{i,c}}+\epsilon/10 .
\end{{equation}}
Baseline 使用 $\epsilon=0$，Improved/ResNet 使用 $\epsilon=0.1$。优化器为 AdamW，cosine 学习率衰减，梯度范数裁剪 5；按验证准确率保存最佳 checkpoint，patience 为 6 个 epoch。选择验证集而非测试集作为早停依据，避免测试集信息泄漏。

\section{{实验结果}}
\begin{{table}}[H]
\centering
\caption{{三组模型的测试结果与训练开销}}
\begin{{tabular}}{{lccccc}}
\toprule
模型 & Test Acc. (\%) & Val Acc. (\%) & 参数量 (M) & 训练 (min) & 最佳 epoch \\
\midrule
{table_rows}
\bottomrule
\end{{tabular}}
\end{{table}}
Improved 比 Baseline 高 {gain:.2f} 个百分点；预训练 ResNet-18 再高 {resnet_gain:.2f} 个百分点。Improved 与 Baseline 的参数量几乎相同，说明提升主要来自数据增强、BN/Dropout 和训练策略，而不是单纯放大模型容量。

\begin{{figure}}[H]
\centering
\includegraphics[width=.88\textwidth]{{../outputs/model_comparison.png}}
\caption{{三组模型的测试准确率、参数量与训练时间对比}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.98\textwidth]{{../outputs/improved/history.png}}
\caption{{Improved CNN 的训练/验证损失与准确率曲线}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\begin{{minipage}}{{.48\textwidth}}\centering
\includegraphics[width=\textwidth]{{../outputs/improved/confusion_matrix.png}}
\end{{minipage}}\hfill
\begin{{minipage}}{{.48\textwidth}}\centering
\includegraphics[width=\textwidth]{{../outputs/improved/per_class_acc.png}}
\end{{minipage}}
\caption{{Improved CNN 的混淆矩阵（左）与每类准确率（右）}}
\end{{figure}}

Improved 的薄弱类别为 {weak_text}。猫/狗、鸟/飞机等类别在低分辨率下共享轮廓与背景线索，是主要混淆来源；这与 CIFAR-10 小图像中纹理和背景相关性强的特点一致。测试集中置信度最高的几个错误为：{error_text}。

\begin{{figure}}[H]
\centering
\includegraphics[width=.92\textwidth]{{../outputs/improved/gradcam.png}}
\caption{{Improved CNN 在测试样本上的 Grad-CAM：颜色越红表示对当前类别贡献越大}}
\end{{figure}}

Grad-CAM 显示模型通常关注主体区域；当主体被遮挡或背景与类别强相关时，注意力会落到背景纹理上。例如部分“ship”样本把水面/天空当作判别依据，部分“cat/dog”样本只关注局部毛发纹理而没有利用整体形状。这解释了为什么单靠增加网络深度不一定能消除语义混淆，也提示后续可使用 CutMix、更强的主体先验或更大输入分辨率。

\section{{讨论与结论}}
Baseline 在第 8 个 epoch 左右验证准确率仍在小幅上升，但训练/验证差距明显；Improved 的验证曲线更平滑，说明数据增强和 BN/Dropout 降低了小数据集上的过拟合。ResNet-18 的残差连接和 ImageNet 预训练特征带来最高准确率，但训练时间与参数量显著更大，适合追求精度而非轻量部署的场景。
本实验的局限是只使用单次固定划分和单随机种子，未做 5 折交叉验证；CIFAR-10 的 32$\times$32 分辨率也限制了细粒度类别区分。后续可比较 CutMix、MixUp、测试时增强和知识蒸馏，并报告多次运行的均值与标准差。
结论：在参数量基本不变的前提下，数据增强、BN/Dropout 和 label smoothing 将测试准确率从 {baseline['test_acc']*100:.2f}\% 提升到 {best['test_acc']*100:.2f}\%；预训练 ResNet-18 达到 {resnet['test_acc']*100:.2f}\%，但计算成本更高。完整代码、测试和结果见开头的 GitHub 实验三分支。
\end{{document}}
"""
    path = REPORT / "report.tex"
    path.write_text(tex, encoding="utf-8")
    for _ in range(2):
        subprocess.run(["xelatex", "-interaction=nonstopmode", "report.tex"], cwd=REPORT, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pdf = REPORT / "report.pdf"
    if pdf.exists():
        target = ROOT / "王亦昕_10245000462_实验三报告.pdf"
        target.write_bytes(pdf.read_bytes())
        print(target)
    else:
        raise SystemExit("xelatex failed")


if __name__ == "__main__":
    main()
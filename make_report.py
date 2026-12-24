"""Build the project-5 report (LaTeX -> PDF, <=8 pages)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
REPORT = ROOT / "report"
REPO = "https://github.com/ArchyixWang/contemporary-artificial-intelligence"
BRANCH = f"{REPO}/tree/experiment-5"


def main() -> None:
    REPORT.mkdir(exist_ok=True)
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    models = summary["models"]
    data = summary["dataset"]
    order = ["text_clean", "text_raw", "image", "concat", "late", "gated", "gated_balanced", "concat_balanced"]
    labels = {
        "text_clean": "文本（清洗）",
        "text_raw": "文本（原始）",
        "image": "图像",
        "concat": "早期拼接",
        "late": "晚期融合",
        "gated": "门控融合",
        "gated_balanced": "门控 + 类别权重",
        "concat_balanced": "拼接 + 类别权重",
    }
    rows = []
    for name in order:
        m = models[name]
        rows.append(
            f"{labels[name]} & {m['accuracy']*100:.2f} & {m['macro_f1']*100:.2f} & {m['fold_accuracy_std']*100:.2f} \\\\"
        )
    table_rows = "\n".join(rows)
    late = models["late"]
    per = late["per_class"]
    per_rows = "\n".join(
        f"{label} & {per[label]['precision']*100:.2f} & {per[label]['recall']*100:.2f} & {per[label]['f1']*100:.2f} \\\\"
        for label in ("positive", "negative", "neutral")
    )
    test_counts = summary["test_label_counts"]
    text_gain = (late["accuracy"] - models["text_clean"]["accuracy"]) * 100
    image_gain = (late["accuracy"] - models["image"]["accuracy"]) * 100
    best_unimodal = max(models["image"]["accuracy"], models["text_clean"]["accuracy"], models["text_raw"]["accuracy"])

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
\geometry{{a4paper,left=1.55cm,right=1.35cm,top=1.9cm,bottom=1.75cm}}
\setmainfont{{TeX Gyre Termes}}
\AtBeginDocument{{\zihao{{-4}}}}
\setstretch{{1.06}}
\setlength{{\parindent}}{{2em}}
\setlength{{\parskip}}{{0pt}}
\ctexset{{section={{format=\heiti\zihao{{4}},beforeskip=1.2ex,afterskip=.6ex}},subsection={{format=\heiti\zihao{{-4}},beforeskip=.8ex,afterskip=.3ex}}}}
\captionsetup{{font=small,labelfont=bf,labelsep=quad}}
\hypersetup{{colorlinks=true,urlcolor=blue,linkcolor=black}}
\pagestyle{{plain}}
\begin{{document}}
\begin{{center}}
\small 课程仓库：\href{{{REPO}}}{{{REPO}}}\quad 实验五分支：\href{{{BRANCH}}}{{{BRANCH}}}
\end{{center}}
\begin{{center}}
{{\heiti\zihao{{2}} 当代人工智能实验五：多模态情感分析}}

\vspace{{0.25cm}}
王亦昕\quad 10245000462
\end{{center}}

\section{{实验目的}}
本实验在匿名图文配对的社交媒体数据上完成 positive / negative / neutral 三分类：从训练集自行划分验证集、调参，预测 511 条无标签测试样本，并报告文本单模态、图像单模态与多模态融合的消融结果。同时，报告记录实现中遇到的 bug 及解决方法、模型设计动机与亮点。

\section{{实验环境与数据}}
Windows 11；Python 3.12；PyTorch 2.11.0+cu128；transformers 4.51.3；scikit-learn；NVIDIA RTX 4060 Laptop 8 GB。数据来自课程提供的 \texttt{{project5.zip}}，包含 {data['train']} 条训练样本、{data['test']} 条测试样本；训练集标签分布为 positive {data['label_counts']['positive']}、negative {data['label_counts']['negative']}、neutral {data['label_counts']['neutral']}，类别明显不平衡，neutral 仅占约 10.5\%。所有图像均为 RGB，文本平均长度约 {data['text_length_mean']:.0f} 个字符；检查确认 4,511 个 guid 均同时存在对应 jpg 与 txt，图片可正常解码。

预处理上，图像由 CLIP 处理器缩放到 224$\times$224 并做标准化；文本保留原始大小写、话题标签和表情，另设一条“清洗文本”分支（去除 URL、RT 前缀和 @mention）做对照。所有特征由冻结的 CLIP ViT-B/32 提取并做 L2 归一化；训练/验证划分只在 4,000 条训练集内部进行，原始测试集不参与任何拟合。

\section{{模型设计}}
\subsection{{为什么选 CLIP + 晚期融合}}
实验数据只有 4,000 条训练样本，若从零训练大模型或全量微调多模态编码器，容易过拟合且训练成本高。CLIP 在大规模图文对上预训练，图像与文本编码器已提供语义对齐的 512 维表示；固定编码器、只训练轻量融合头，可以在小数据上快速比较多种融合方式，并保证消融公平。图~\ref{{fig:pipeline}} 给出整体流程：文本/图像分别经过 CLIP 编码器得到特征，再送入融合模块。

\begin{{figure}}[H]
\centering
\includegraphics[width=.94\textwidth]{{../outputs/fig_pipeline.png}}
\caption{{多模态情感分类流程；晚期融合为最终模型}}
\label{{fig:pipeline}}
\end{{figure}}

\subsection{{五种对照架构}}
设文本与图像特征分别为 $e_t,e_i\in\mathbb{{R}}^{{512}}$。本实验比较：
\begin{{enumerate}}
    \item 文本单模态：$z=f_t(e_t)$；
    \item 图像单模态：$z=f_i(e_i)$；
    \item 早期拼接：$z=g([e_t;e_i])$；
    \item 晚期融合：$z=\lambda f_t(e_t)+(1-\lambda)f_i(e_i)$，其中 $\lambda=\sigma(w_t)$ 为可学习权重；
    \item 门控融合：$z=g(\gamma\odot h_t(e_t)+(1-\gamma)\odot h_i(e_i))$，其中 $\gamma=\sigma(W[e_t;e_i])$，并额外使用两个单模态辅助分类损失。
\end{{enumerate}}
$f_t,f_i,g,h$ 均为两层 MLP，包含 LayerNorm、GELU 和 Dropout。门控融合试图让模型按样本动态分配两模态权重；晚期融合只学习两个模态的全局 logit 权重，参数更少、方差更低。最终模型通过 5 折 OOF 准确率选择为晚期融合。

\section{{实验设置}}
采用分层 5 折交叉验证（StratifiedKFold，shuffle，seed=42）：每折 3,200 条训练、800 条验证，报告 4,000 条 OOF 预测的 Accuracy 与 Macro-F1；测试集使用 5 折模型概率平均。优化器为 AdamW（lr=1e-3，weight decay=1e-4），batch size=128，最多 60 epochs，cosine 衰减，label smoothing=0.05，按验证损失早停（patience=15）。MLP 隐层 256（拼接 512），dropout=0.3。所有特征与标签均使用同一随机种子；对比实验固定除融合结构外的其他变量。文本清洗、类别权重和特征标准化作为附加对照。

\section{{实验结果与分析}}
\subsection{{消融实验}}
表~\ref{{tab:ablation}} 与图~\ref{{fig:ablation}} 给出主要结果。最好的单模态是图像（{models['image']['accuracy']*100:.2f}\%），文本清洗后为 {models['text_clean']['accuracy']*100:.2f}\%、原始文本为 {models['text_raw']['accuracy']*100:.2f}\%。三种融合均优于单模态：早期拼接 {models['concat']['accuracy']*100:.2f}\%，门控融合 {models['gated']['accuracy']*100:.2f}\%，晚期融合最高，达到 \textbf{{{late['accuracy']*100:.2f}\%}}，Macro-F1 为 {late['macro_f1']*100:.2f}\%。相比最好的单模态提升 {(late['accuracy']-best_unimodal)*100:.2f} 个百分点，且 5 折标准差仅 {late['fold_accuracy_std']*100:.2f}\%，说明融合收益稳定。

\begin{{table}}[H]
\centering
\caption{{5 折 OOF 消融结果（\%，标准差为 5 折准确率标准差）}}
\label{{tab:ablation}}
\begin{{tabular}}{{lccc}}
\toprule
模型 & Accuracy & Macro-F1 & 5 折标准差 \\
\midrule
{table_rows}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.90\textwidth]{{../outputs/fig_ablation.png}}
\caption{{文本、图像与融合模型的 5 折 OOF 对比}}
\label{{fig:ablation}}
\end{{figure}}

\subsection{{细粒度结果与错误分析}}
表~\ref{{tab:perclass}} 和图~\ref{{fig:confusion}} 给出晚期融合的每类指标与混淆矩阵。positive 的 F1 达到 {per['positive']['f1']*100:.2f}\%，negative 为 {per['negative']['f1']*100:.2f}\%，neutral 只有 {per['neutral']['f1']*100:.2f}\%。最突出的错误是 neutral 被大量误判为 positive（{late['confusion_matrix'][2][0]} 条）和 negative（{late['confusion_matrix'][2][1]} 条），neutral 召回仅 {per['neutral']['recall']*100:.2f}\%；其次是 positive 与 negative 的互相混淆（{late['confusion_matrix'][0][1]} 与 {late['confusion_matrix'][1][0]} 条）。这既来自类别不平衡，也来自推文情感本身的边界模糊：反讽、新闻式叙述、纯事实描述常被标成 neutral，但其词汇或配图带有明显情绪。

\begin{{table}}[H]
\centering
\caption{{晚期融合的每类指标（\%）}}
\label{{tab:perclass}}
\begin{{tabular}}{{lccc}}
\toprule
类别 & Precision & Recall & F1 \\
\midrule
{per_rows}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\begin{{minipage}}{{.47\textwidth}}\centering
\includegraphics[width=\textwidth]{{../outputs/fig_confusion.png}}
\end{{minipage}}\hfill
\begin{{minipage}}{{.47\textwidth}}\centering
\includegraphics[width=\textwidth]{{../outputs/fig_per_class.png}}
\end{{minipage}}
\caption{{晚期融合的 OOF 混淆矩阵与每类 P/R/F1}}
\label{{fig:confusion}}
\end{{figure}}

图~\ref{{fig:bad}} 展示了置信度最高的错误样例。例如“Me owl! Up till the wee hours finishing this off was fowl!”属于双关/玩笑，模型以 0.99 置信度判成 positive；带“STOP TORTURE”文字的海报被判成 negative；而多条 neutral 样例因配图或话题标签情绪强烈被判为 positive。说明模型容易依赖显眼的文字/图像情绪线索，而忽略整体语境与标注者视角。

\begin{{figure}}[H]
\centering
\includegraphics[width=.96\textwidth]{{../outputs/fig_bad_cases.png}}
\caption{{高置信度误分类验证样例（真实标签、预测标签与置信度）}}
\label{{fig:bad}}
\end{{figure}}

\subsection{{附加对照}}
文本清洗略低于原始文本（{models['text_clean']['accuracy']*100:.2f}\% 对 {models['text_raw']['accuracy']*100:.2f}\%），说明 RT、话题标签、拼写风格与表情本身是情感信号，过度清洗会丢失信息。类别权重把 neutral 召回率从 {models['gated']['per_class']['neutral']['recall']*100:.1f}\% 提高到 {models['gated_balanced']['per_class']['neutral']['recall']*100:.1f}\%，但 neutral 精确率从 {models['gated']['per_class']['neutral']['precision']*100:.1f}\% 降到 {models['gated_balanced']['per_class']['neutral']['precision']*100:.1f}\%，整体准确率从 {models['gated']['accuracy']*100:.2f}\% 降到 {models['gated_balanced']['accuracy']*100:.2f}\%，Macro-F1 也略降，因此最终未采用类别权重。特征标准化的两个版本未超过原始晚期融合，说明 L2 归一化后的 CLIP 特征已适合 LayerNorm MLP。测试集预测分布为 positive {test_counts['positive']}、negative {test_counts['negative']}、neutral {test_counts['neutral']}，与训练集的类别偏斜一致。

\section{{实现中遇到的问题与解决}}
\begin{{enumerate}}
    \item \textbf{{原始文本对象传错类型}}：最初把包含 \texttt{{Sample}} 对象的列表直接传给 CLIP 的 \texttt{{text=}} 参数，processor 无法迭代字符串。改为先提取纯文本列表，再分别构造清洗/原始文本两条特征分支，并在写入缓存前断言每个模态都是 $(N,512)$ 的 float 数组。
    \item \textbf{{类别加权时验证损失设备不一致}}：在 GPU 上训练带类别权重的门控模型时，验证阶段把概率转成 CPU Tensor，导致 \texttt{{CrossEntropyLoss(weight=cuda)}} 报 “Expected all tensors to be on the same device”。修复是把验证 logits 与标签显式移动到训练设备后再计算损失，保证早停判据一致。
    \item \textbf{{增量实验覆盖汇总文件}}：补充标准化与交互特征实验时，脚本只把本次运行的模型写入 \texttt{{summary.json}}，一度丢掉之前的消融结果。改为读取已有 summary 后按模型名合并，并把最终测试集明确指定为 \texttt{{late}}，避免最后一次临时实验误写测试预测。
\end{{enumerate}}

\section{{讨论与总结}}
本实验的亮点是：在冻结 CLIP 特征上做了较完整的融合对照（文本、图像、早期拼接、晚期、门控，另有类别权重、文本清洗、特征标准化与显式交互特征），采用 5 折 OOF 而非单次划分，并用 5 折概率平均生成测试预测；同时结合每类指标、混淆矩阵和高置信度错误样例分析模型行为。结果显示：在本数据规模下，简单、低方差的晚期融合反而略优于参数更多的门控网络；多模态互补性带来约 3.7 个百分点的准确率提升，但 neutral 仍是瓶颈。

局限包括：CLIP 编码器完全冻结，未利用领域数据微调；没有对图像做水平翻转/裁剪特征增强；测试集分布和标签噪声无法直接验证；仅用单一随机种子的 5 折，后续可重复多个种子并报告置信区间。未来可尝试：用 LoRA 轻量微调 CLIP、引入 BLIP/CLIP 跨模态注意力、对 neutral 采用阈值/代价敏感决策、用伪标签和置信学习处理疑似错标。按课程要求，最终测试集标签已写入 \texttt{{test\_without\_label.txt}}，代码、环境与复现步骤见 README 及开头 GitHub 仓库。

\begin{{thebibliography}}{{9}}
\bibitem{{radford2021clip}} Radford A, Kim J W, Hallacy C, et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021.
\bibitem{{arevalo2017gmu}} Arevalo J, Solorio T, Montes-y-Gómez M, et al. Gated Multimodal Units for Information Fusion. ICLR Workshop, 2017.
\bibitem{{baltrusaitis2019multimodal}} Baltrušaitis T, Ahuja C, Morency L P. Multimodal Machine Learning: A Survey and Taxonomy. IEEE TPAMI, 2019.
\end{{thebibliography}}
\end{{document}}
"""
    path = REPORT / "report.tex"
    path.write_text(tex, encoding="utf-8")
    for _ in range(2):
        subprocess.run(["xelatex", "-interaction=nonstopmode", "report.tex"], cwd=REPORT, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pdf = REPORT / "report.pdf"
    if not pdf.exists():
        raise SystemExit("xelatex failed")
    target = ROOT / "王亦昕_10245000462_实验五报告.pdf"
    target.write_bytes(pdf.read_bytes())
    print(target)


if __name__ == "__main__":
    main()
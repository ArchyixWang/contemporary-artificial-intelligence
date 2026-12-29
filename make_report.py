"""Build the project-5 report using the unmodified course LaTeX template."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
REPORT = ROOT / "report"
TEMPLATE = ROOT.parent / "实验报告模板(1).tex"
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
    best_unimodal = max(models["image"]["accuracy"], models["text_clean"]["accuracy"], models["text_raw"]["accuracy"])

    preamble = TEMPLATE.read_text(encoding="utf-8").split(r"\begin{document}")[0] + r"\begin{document}" + "\n"
    body = rf"""

\begin{{center}}
\small 课程仓库：\href{{{REPO}}}{{{REPO}}}\quad 实验五分支：\href{{{BRANCH}}}{{{BRANCH}}}
\end{{center}}

\begin{{center}}
    {{\heiti\zihao{{2}} 多模态图文情感分析}}

    \vspace{{0.5cm}}

    \begin{{tabular}}{{rlrl}}
        课程名称： & 当代人工智能 &
        实验名称： & 实验五：多模态情感分析 \\
        学生姓名： & 王亦昕 &
        学生学号： & 10245000462 \\
    \end{{tabular}}
\end{{center}}

\vspace{{0.3cm}}

\section{{实验目的}}
本实验在匿名图文配对的社交媒体数据上完成 positive / negative / neutral 三分类：从训练集自行划分验证集、调整超参数，预测 511 条无标签测试样本，并报告文本单模态、图像单模态与多模态融合的消融结果。报告同时记录实现中遇到的问题及解决方法、模型设计动机、验证集结果与错误分析。

\section{{实验环境}}
\begin{{itemize}}
    \item 操作系统：Windows 11
    \item 编程语言：Python 3.12
    \item 深度学习框架：PyTorch 2.11.0+cu128
    \item 预训练模型库：HuggingFace transformers 4.51.3（CLIP ViT-B/32）
    \item 其他依赖：scikit-learn、NumPy、Matplotlib、Pillow
    \item GPU：NVIDIA RTX 4060 Laptop 8 GB
\end{{itemize}}

\section{{实验原理}}
\subsection{{多模态情感分类问题定义}}
给定文本 $t$ 与配对图像 $v$，模型学习映射 $f_\theta:(t,v)\mapsto y\in\{{\text{{positive}},\text{{negative}},\text{{neutral}}\}}$。训练数据共有 {data['train']} 条，标签为 positive {data['label_counts']['positive']}、negative {data['label_counts']['negative']}、neutral {data['label_counts']['neutral']}；neutral 仅占约 10.5\%，因此除整体准确率外还报告 Macro-F1 与每类召回率。测试集 {data['test']} 条，不参与任何拟合。

\subsection{{冻结 CLIP 特征与晚期融合}}
训练集仅有 4,000 条，全量微调图文编码器容易过拟合。CLIP 在大规模图文对上预训练，图像和文本编码器已提供语义对齐的 512 维表示。本实验冻结两个编码器，设 $e_t,e_i\in\mathbb{{R}}^{{512}}$ 为 L2 归一化特征，比较文本单模态、图像单模态、早期拼接、晚期融合与门控融合。最终采用的晚期融合为
\begin{{equation}}
z=\lambda f_t(e_t)+(1-\lambda)f_i(e_i),\qquad
\lambda=\frac{{\exp(w_t)}}{{\exp(w_t)+\exp(w_i)}},
\end{{equation}}
其中 $f_t,f_i$ 为带 LayerNorm、GELU、Dropout 的两层 MLP，$w_t,w_i$ 为可学习权重。该结构保留两种模态各自的判别模式，只学习全局融合权重，参数量与方差都低于门控融合。分类损失采用带 label smoothing 的交叉熵：
\begin{{equation}}
\mathcal{{L}}=-\frac{{1}}{{N}}\sum_{{i=1}}^{{N}}\sum_{{c=1}}^{{3}}\tilde y_{{i,c}}\log p_\theta(c\mid t_i,v_i).
\end{{equation}}
整体流程如图~\ref{{fig:pipeline}} 所示：文本和图像分别经 CLIP 编码器得到 512 维特征，再进入晚期融合的两个独立分类头。

\begin{{figure}}[H]
    \centering
    \includegraphics[width=.80\textwidth]{{../outputs/fig_pipeline.png}}
    \caption{{多模态情感分类流程；最终采用右侧可学习 logit 权重的晚期融合}}
    \label{{fig:pipeline}}
\end{{figure}}

\section{{实验方法}}
\subsection{{数据处理}}
数据来自 \texttt{{project5.zip}}，每条样本包含唯一 guid 对应的 jpg 与 txt；检查确认 4,511 条样本均无缺失文件或损坏图片，训练文本平均长度约 {data['text_length_mean']:.0f} 个字符。图像由 CLIP processor 缩放至 224$\times$224 并标准化。文本设置两条特征分支：保留原始大小写、话题标签和表情的原始文本，以及去除 URL、RT 前缀与 @mention 的清洗文本。原始测试集保持不动，仅在 4,000 条训练集内做分层 5 折划分（每折 3,200 训练、800 验证）。

\subsection{{模型实现}}
文本与图像分别经 CLIP 编码器得到 512 维特征并做 L2 归一化；融合头由 LayerNorm、Linear、GELU、Dropout 组成。晚期融合的核心实现如下：
\begin{{lstlisting}}[language=Python]
class LateFusion(nn.Module):
    def __init__(self, hidden=256, dropout=0.3):
        super().__init__()
        self.text_head = MLP(512, hidden, dropout)
        self.image_head = MLP(512, hidden, dropout)
        self.log_weights = nn.Parameter(torch.zeros(2))

    def forward(self, image, text):
        w = torch.softmax(self.log_weights, dim=0)
        return w[0] * self.text_head(text) + w[1] * self.image_head(image)
\end{{lstlisting}}

\subsection{{训练与验证设置}}
所有模型使用相同划分、随机种子 42 与训练配置：AdamW（学习率 $10^{{-3}}$，weight decay $10^{{-4}}$），batch size 128，最多 60 个 epoch，cosine 学习率衰减，label smoothing 0.05，验证损失早停 patience=15。默认 MLP 隐层 256（拼接融合 512），Dropout 0.3。每折报告验证集准确率，最终汇总 4,000 条 out-of-fold（OOF）预测；测试集使用 5 折模型概率平均。除融合结构外，其余变量保持一致；文本清洗、类别权重与特征标准化作为附加对照。

\section{{实验结果与分析}}
\subsection{{定量结果}}
表~\ref{{tab:ablation}} 与图~\ref{{fig:ablation}} 给出消融结果。最好的单模态为图像（{models['image']['accuracy']*100:.2f}\%），清洗文本与原始文本分别为 {models['text_clean']['accuracy']*100:.2f}\% 和 {models['text_raw']['accuracy']*100:.2f}\%。三种融合均超过单模态：早期拼接 {models['concat']['accuracy']*100:.2f}\%，门控融合 {models['gated']['accuracy']*100:.2f}\%，晚期融合最高，达到 \textbf{{{late['accuracy']*100:.2f}\%}}，Macro-F1 为 {late['macro_f1']*100:.2f}\%。相比最好的单模态提升 {(late['accuracy']-best_unimodal)*100:.2f} 个百分点，5 折准确率标准差仅 {late['fold_accuracy_std']*100:.2f}\%。

\begin{{table}}[H]
    \centering
    \caption{{5 折 OOF 消融结果}}
    \label{{tab:ablation}}
    \begin{{tabular}}{{lccc}}
        \toprule
        模型 & Accuracy (\%) & Macro-F1 (\%) & 5 折标准差 (\%) \\
        \midrule
{table_rows}
        \bottomrule
    \end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=.82\textwidth]{{../outputs/fig_ablation.png}}
    \caption{{文本、图像与融合模型的 5 折 OOF 对比}}
    \label{{fig:ablation}}
\end{{figure}}

\subsection{{可视化分析}}
表~\ref{{tab:perclass}} 与图~\ref{{fig:confusion}} 给出晚期融合的每类指标和混淆矩阵。positive 的 F1 为 {per['positive']['f1']*100:.2f}\%，negative 为 {per['negative']['f1']*100:.2f}\%，neutral 只有 {per['neutral']['f1']*100:.2f}\%。最突出的错误是 neutral 被判为 positive（{late['confusion_matrix'][2][0]} 条）和 negative（{late['confusion_matrix'][2][1]} 条），neutral 召回率仅 {per['neutral']['recall']*100:.2f}\%；其次是 positive 与 negative 的互相混淆（{late['confusion_matrix'][0][1]} 与 {late['confusion_matrix'][1][0]} 条）。

\begin{{table}}[H]
    \centering
    \caption{{晚期融合的每类指标}}
    \label{{tab:perclass}}
    \begin{{tabular}}{{lccc}}
        \toprule
        类别 & Precision (\%) & Recall (\%) & F1 (\%) \\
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

图~\ref{{fig:bad}} 给出了置信度最高的错误样例：双关语“Me owl!”被以 0.99 置信度判为 positive；带“STOP TORTURE”文字的海报被判为 negative；多条真实标签为 neutral 的样例因配图或话题标签情绪强烈被判为 positive。模型容易依赖显眼的文字/图像情绪线索，而忽略整体语境与标注者视角。

\begin{{figure}}[H]
    \centering
    \includegraphics[width=.92\textwidth]{{../outputs/fig_bad_cases.png}}
    \caption{{高置信度误分类验证样例（真实标签、预测标签与置信度）}}
    \label{{fig:bad}}
\end{{figure}}

\subsection{{附加对照}}
文本清洗略低于原始文本（{models['text_clean']['accuracy']*100:.2f}\% 对 {models['text_raw']['accuracy']*100:.2f}\%），说明 RT、话题标签和原始表达风格本身含有情感信息。类别权重把 neutral 召回率从 {models['gated']['per_class']['neutral']['recall']*100:.1f}\% 提高到 {models['gated_balanced']['per_class']['neutral']['recall']*100:.1f}\%，但 neutral 精确率从 {models['gated']['per_class']['neutral']['precision']*100:.1f}\% 降到 {models['gated_balanced']['per_class']['neutral']['precision']*100:.1f}\%，整体准确率从 {models['gated']['accuracy']*100:.2f}\% 降到 {models['gated_balanced']['accuracy']*100:.2f}\%，Macro-F1 也略降，因此最终未使用类别权重。特征标准化与显式交互特征的版本也未超过原始晚期融合。测试集预测分布为 positive {test_counts['positive']}、negative {test_counts['negative']}、neutral {test_counts['neutral']}，与训练集类别偏斜一致。

\section{{讨论}}
\subsection{{实现中遇到的问题与解决}}
\begin{{enumerate}}
    \item \textbf{{原始文本对象传错类型}}：最初把包含 \texttt{{Sample}} 对象的列表直接传给 CLIP 的 \texttt{{text=}} 参数，processor 无法迭代字符串。改为先提取纯文本列表，再分别构造清洗/原始文本两条特征分支，并在写入缓存前断言每个模态都是 $(N,512)$ 的 float 数组。
    \item \textbf{{类别加权时验证损失设备不一致}}：在 GPU 上训练带类别权重的门控模型时，验证阶段把概率转成 CPU Tensor，导致 \texttt{{CrossEntropyLoss(weight=cuda)}} 报 “Expected all tensors to be on the same device”。修复是把验证 logits 与标签显式移到训练设备后再计算损失，保证早停判据一致。
    \item \textbf{{增量实验覆盖汇总文件}}：补充标准化与交互特征实验时，脚本只把本次运行的模型写入 \texttt{{summary.json}}，一度丢失之前的消融结果。改为读取已有 summary 后按模型名合并，并明确把最终测试集模型指定为 \texttt{{late}}。
\end{{enumerate}}

\subsection{{设计亮点与局限}}
本实验的亮点是：在冻结 CLIP 特征上做了较完整的融合对照（文本、图像、早期拼接、晚期、门控，另有类别权重、文本清洗、特征标准化与显式交互特征），使用 5 折 OOF 而非单次划分，并用 5 折概率平均生成测试预测；同时结合每类指标、混淆矩阵和高置信度错误样例分析模型行为。结果显示：在本数据规模下，简单、低方差的晚期融合略优于参数更多的门控网络；多模态互补性带来约 3.7 个百分点的准确率提升，但 neutral 仍是瓶颈。

局限包括：CLIP 编码器完全冻结，未利用领域数据微调；没有对图像做水平翻转或裁剪特征增强；测试集分布和标签噪声无法直接验证；仅用单一随机种子的 5 折，后续可重复多个种子并报告置信区间。未来可尝试用 LoRA 轻量微调 CLIP、引入 CLIP/BLIP 跨模态注意力、对 neutral 采用阈值或代价敏感决策、用伪标签和置信学习处理疑似错标。

\section{{实验总结}}
本实验完成了图文三分类数据的读取与检查、CLIP 双模态特征提取、五种融合结构对照、文本/图像消融、类别权重与文本清洗对照，以及测试集预测。最终晚期融合在 5 折 OOF 上达到 {late['accuracy']*100:.2f}\% 准确率和 {late['macro_f1']*100:.2f}\% Macro-F1，代码、环境与复现步骤见开头的 GitHub 实验五分支及 README。测试集预测标签已写入 \texttt{{test\_without\_label.txt}}。

\begin{{thebibliography}}{{9}}
\bibitem{{radford2021clip}} Radford A, Kim J W, Hallacy C, et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021.
\bibitem{{arevalo2017gmu}} Arevalo J, Solorio T, Montes-y-Gómez M, et al. Gated Multimodal Units for Information Fusion. ICLR Workshop, 2017.
\bibitem{{baltrusaitis2019multimodal}} Baltrušaitis T, Ahuja C, Morency L P. Multimodal Machine Learning: A Survey and Taxonomy. IEEE TPAMI, 2019.
\end{{thebibliography}}

\end{{document}}
"""
    path = REPORT / "report.tex"
    path.write_text(preamble + body, encoding="utf-8")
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
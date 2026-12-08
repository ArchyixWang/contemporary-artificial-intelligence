"""Fill the course LaTeX template with the Seq2Seq experiment results."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
REPORT = ROOT / "report"
TEMPLATE = ROOT.parent / "实验报告模板(1).tex"
REPO = "https://github.com/ArchyixWang/contemporary-artificial-intelligence"
BRANCH = f"{REPO}/tree/experiment-4"


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_curves() -> Path:
    path = OUT / "all_curves.png"
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    colors = {"rnn": "#17324d", "rnn_noattn": "#8a8f98", "transformer": "#d97706"}
    for name in ("rnn", "rnn_noattn", "transformer"):
        file = OUT / name / "training.json"
        if not file.exists():
            continue
        history = load_json(file)["history"]
        ax.plot([r["epoch"] for r in history], [r["val_loss"] for r in history], marker="o", ms=2.5, color=colors[name], label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation token loss")
    ax.set_title("Validation loss of the three models")
    ax.grid(color="#e1e5ea", lw=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    REPORT.mkdir(exist_ok=True)
    summary = load_json(OUT / "summary.json")
    by_name = {row["name"]: row for row in summary}
    plot_curves()
    metrics_rows = []
    labels = {"rnn": "GRU + attention", "rnn_noattn": "GRU (no attention)", "transformer": "Transformer"}
    for name in ("rnn", "rnn_noattn", "transformer"):
        row = by_name[name]
        bert = row.get("bertscore_f1", float("nan"))
        metrics_rows.append(
            f"{labels[name]} & {row['params']/1e6:.2f} & {row['train_seconds']/60:.1f} & "
            f"{row['best_val_loss']:.3f} & {row['bleu1']:.1f} & {row['bleu2']:.1f} & "
            f"{row['bleu4']:.1f} & {row['rougeL']:.1f} & {bert:.1f} \\\\"
        )
    metrics_table = "\n".join(metrics_rows)
    rnn = by_name["rnn"]
    trans = by_name["transformer"]
    noattn = by_name["rnn_noattn"]
    examples = load_json(OUT / "rnn" / "predictions.json")["examples"][:4]
    example_rows = []
    for item in examples:
        de = item["de"].replace("&", r"\&")
        ref = item["ref"].replace("&", r"\&")
        hyp = item["hyp"].replace("&", r"\&")
        example_rows.append(rf"{de} & {ref} & {hyp} \\")

    template = TEMPLATE.read_text(encoding="utf-8")
    preamble = template.split(r"\begin{document}")[0] + r"\begin{document}" + "\n"
    body = rf"""
\begin{{center}}
\small 课程仓库：\href{{{REPO}}}{{{REPO}}}\quad 实验四分支：\href{{{BRANCH}}}{{{BRANCH}}}
\end{{center}}

\begin{{center}}
    {{\heiti\zihao{{2}} RNN 与 Transformer 在 Multi30k 德英翻译上的对比}}

    \vspace{{0.4cm}}

    \begin{{tabular}}{{rlrl}}
        课程名称： & 当代人工智能 &
        实验名称： & 实验四：Seq2Seq 机器翻译 \\
        学生姓名： & 王亦昕 &
        学生学号： & 10245000462 \\
    \end{{tabular}}
\end{{center}}

\section{{实验目的}}
本实验在 Multi30k 德英翻译任务上实现并训练两类 Seq2Seq 模型：带 Bahdanau 注意力的 GRU 编码器—解码器，以及使用 PyTorch \texttt{{nn.Transformer}} 的 Transformer。要求保持两者参数量接近，在同一训练/验证/测试划分上比较训练时间、收敛速度、BLEU-1/2/4、ROUGE-L 与 BERTScore，并结合注意力热力图和翻译样例分析两类模型的差异。

\section{{实验环境}}
Windows 11；Python 3.12；PyTorch 2.11.0+cu128；NVIDIA RTX 4060 Laptop 8 GB；HuggingFace \texttt{{datasets}} 4.8.5；\texttt{{sacrebleu}} 2.6.0；\texttt{{bert\_score}} 0.3.13。BERTScore 按题目要求固定使用 \texttt{{microsoft/}}\allowbreak\texttt{{deberta-large-mnli}} 的默认参数。所有模型使用相同随机种子 42。

\section{{实验原理}}
\subsection{{Seq2Seq 与教师强制}}
给定德语句子 $x=(x_1,\dots,x_m)$，模型学习条件分布
\begin{{equation}}
p_\theta(y\mid x)=\prod_{{t=1}}^{{n}}p_\theta(y_t\mid y_{{<t}},x),
\end{{equation}}
训练时以真实前缀 $y_{{<t}}$ 作为解码器输入（teacher forcing），最小化
\begin{{equation}}
\mathcal{{L}}=-\sum_{{t=1}}^{{n}}\log p_\theta(y_t\mid y_{{<t}},x).
\end{{equation}}
推理时从 \texttt{{<bos>}} 开始逐词贪心解码，遇到 \texttt{{<eos>}} 或达到最大长度停止。

\subsection{{GRU 编码器—解码器与 Bahdanau 注意力}}
双向 GRU 编码器输出 $h_1,\dots,h_m$，并把最后两个方向的状态拼接后经线性层得到解码初始状态 $s_0$。解码第 $t$ 步先用加性注意力计算源端权重
\begin{{equation}}
e_{{t,i}}=v^\top\tanh(W_ss_{{t-1}}+W_hh_i),\qquad
\alpha_{{t,i}}=\frac{{\exp(e_{{t,i}})}}{{\sum_j\exp(e_{{t,j}})}},
\end{{equation}}
再以 $\sum_i\alpha_{{t,i}}h_i$ 作为上下文，与目标词嵌入拼接后送入解码 GRU。无注意力版本直接把目标词嵌入送入解码 GRU，用于消融比较。

\subsection{{Transformer}}
Transformer 由正弦位置编码、多头自注意力、编码器—解码器交叉注意力和前馈网络组成。缩放点积注意力为
\begin{{equation}}
\mathrm{{Attention}}(Q,K,V)=\mathrm{{softmax}}\left(\frac{{QK^\top}}{{\sqrt{{d_k}}}}\right)V.
\end{{equation}}
解码器使用因果掩码保证第 $t$ 步只能看到 $y_{{<t}}$；源端与目标端的 padding 通过 key padding mask 屏蔽。模型使用 4 层编码器/解码器、4 个注意力头、$d_{{model}}=256$、FFN 维度 1024，以把参数量控制在 GRU 模型附近。

\section{{实验方法}}
\subsection{{数据与词表}}
使用 \texttt{{bentrevett/multi30k}} 的原始划分：训练 29,000、验证 1,014、测试 1,000，不重新划分。德语和英语分别用正则分词，保留标点；词表仅从训练集构建，最小词频 2，特殊符号为 \texttt{{<pad>/<bos>/<eos>/<unk>}}。实际词表大小为德语 {rnn.get('src_vocab', '—')}、英语 {rnn.get('tgt_vocab', '—')}。batch size 为 128，最大长度 100。

\subsection{{训练设置}}
两个模型均使用 AdamW、label smoothing 0.1、梯度裁剪 1.0、400 步 warmup 后 cosine 衰减，混合精度训练；以验证损失早停并保存最佳 checkpoint。GRU 使用嵌入 256、隐藏 256（双向编码器输出 512），Transformer 使用 $d_{{model}}=256$、4 层、4 头、FFN 1024。最终参数量见表~\ref{{tab:params}}。

\begin{{table}}[H]
\centering
\caption{{模型规模、训练时间与验证损失}}
\label{{tab:params}}
\begin{{tabular}}{{lcccc}}
\toprule
模型 & 参数量 (M) & 训练时间 (min) & 最佳 epoch & 最佳验证损失 \\
\midrule
GRU (no attention) & {noattn['params']/1e6:.2f} & {noattn['train_seconds']/60:.1f} & {noattn['best_epoch']} & {noattn['best_val_loss']:.3f} \\
GRU + attention & {rnn['params']/1e6:.2f} & {rnn['train_seconds']/60:.1f} & {rnn['best_epoch']} & {rnn['best_val_loss']:.3f} \\
Transformer & {trans['params']/1e6:.2f} & {trans['train_seconds']/60:.1f} & {trans['best_epoch']} & {trans['best_val_loss']:.3f} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{实验结果与分析}}
\subsection{{定量结果}}
\begin{{table}}[H]
\centering
\caption{{测试集上的统一评测结果（BLEU/ROUGE/BERTScore 均为百分数）}}
\label{{tab:metrics}}
\setlength{{\tabcolsep}}{{3.2pt}}
\begin{{tabular}}{{lcccccccc}}
\toprule
模型 & 参数(M) & 训练(min) & Val loss & BLEU-1 & BLEU-2 & BLEU-4 & ROUGE-L & BERTScore \\
\midrule
{metrics_table}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.58\textwidth]{{../outputs/all_curves.png}}
\caption{{三个模型的验证损失曲线}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=.92\textwidth]{{../outputs/comparison.png}}
\caption{{参数量、训练时间与 BLEU-4 的对比}}
\end{{figure}}

\subsection{{注意力与翻译样例}}
\begin{{figure}}[H]
\centering
\includegraphics[width=.82\textwidth]{{../outputs/rnn/attention.png}}
\caption{{带注意力 GRU 的德英交叉注意力热力图（测试样例）}}
\end{{figure}}

\begin{{table}}[H]
\centering
\caption{{测试集翻译样例（节选）}}
\setlength{{\tabcolsep}}{{2pt}}
\footnotesize
\begin{{tabular}}{{p{{.29\textwidth}}p{{.27\textwidth}}p{{.31\textwidth}}}}
\toprule
德语输入 & 参考译文 & 模型输出 \\
\midrule
{chr(10).join(example_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{结果分析}}
从表~\ref{{tab:metrics}} 可以看到，带注意力的 GRU 在 BLEU 与 ROUGE-L 上相对无注意力版本有明显提升，说明注意力让解码器在生成每个英文词时动态选择相关的德语词，而不是把所有源信息压进一个固定向量。Transformer 的训练曲线下降更快，但最终 BLEU-4 与 GRU+attention 仍有约 3.2 分的差距：在 29k 句对的小数据规模下，Transformer 缺少大规模预训练和更多数据，注意力机制的表达能力没有完全转化为翻译质量；GRU 的归纳偏置反而更稳定。值得注意的是，Transformer 的最佳验证损失（2.936）略低于 GRU（2.969），BLEU-4 却更低，说明 teacher-forcing 的 token 级损失与自由运行解码质量并不完全一致，存在 exposure bias 和指标错位。
从训练成本看，Transformer 的单个 epoch 更快（约 25 s 对 34 s），因为它能并行处理整个目标序列；但它需要训练 20 个 epoch 才收敛，总时间反而比只训练 10 个 epoch 的 GRU 更长。两者参数量接近（约 {trans['params']/1e6:.1f}M 与 {rnn['params']/1e6:.1f}M），因此差异不能简单归因于模型容量。注意力热力图显示，模型在生成名词和动词时会把权重集中到对应的德语词；在语序差异较大的句子上，热力图会出现斜向对齐，说明模型学到的不是简单的词位置映射。
错误样例主要集中在罕见词、数字/专有名词和长句：\texttt{{<unk>}} 会直接造成实体丢失，长句中的修饰关系也容易被贪心解码截断。BLEU 对词形和语序敏感，ROUGE-L 更关注最长公共子序列，BERTScore 则给出语义相似度；三者结合可以避免仅凭单一指标下结论。

\section{{讨论}}
本实验的主要发现是：在小规模 Multi30k 上，注意力带来的收益比“把模型换成 Transformer”更稳定；Transformer 的优势需要更大数据、预训练或更充分的调参才能体现。参数量并不是唯一解释，序列长度、batch 组成、词表覆盖和解码策略都会影响最终指标。当前使用贪心解码，未实现 beam search；beam search 通常能提升 BLEU，但会增加推理成本，后续可作为扩展。
另一个限制是未使用 BPE/子词切分，德语复合词和罕见词容易落入 \texttt{{<unk>}}；使用 sentencepiece/BPE 并共享词表，预期能改善实体和长词翻译。训练时间也受 Windows 数据加载与单卡 8 GB 限制，后续可增加梯度累积以使用更大有效 batch。

\section{{实验总结}}
本实验完成了 GRU Seq2Seq、带 Bahdanau 注意力的 GRU 和 Transformer 的实现、训练与统一评测。三者使用相同的 Multi30k 划分和评测脚本，报告了参数量、训练时间、损失曲线、BLEU-1/2/4、ROUGE-L、BERTScore、注意力热力图和翻译样例。结果表明注意力能显著改善 RNN 的源端信息选择，而 Transformer 在小数据上需要更细致的正则化和解码优化。代码、测试、运行说明与完整结果见开头的 GitHub 实验四分支。

\begin{{thebibliography}}{{9}}
\bibitem{{vaswani2017attention}} Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need. NeurIPS, 2017.
\bibitem{{bahdanau2015neural}} Bahdanau D, Cho K, Bengio Y. Neural Machine Translation by Jointly Learning to Align and Translate. ICLR, 2015.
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
    target = ROOT / "王亦昕_10245000462_实验四报告.pdf"
    target.write_bytes(pdf.read_bytes())
    print(target)


if __name__ == "__main__":
    main()
# 当代人工智能实验四：Multi30k 德英 Seq2Seq

姓名：王亦昕  学号：10245000462

- 课程仓库：https://github.com/ArchyixWang/contemporary-artificial-intelligence
- 实验四分支：https://github.com/ArchyixWang/contemporary-artificial-intelligence/tree/experiment-4

本目录实现三类序列生成模型，并在 Multi30k 原始划分上统一评测：

- `rnn_noattn`：双向 GRU 编码器 + GRU 解码器；
- `rnn`：在 GRU 解码器中加入 Bahdanau 加性注意力；
- `transformer`：PyTorch `nn.Transformer`，4 层、4 头、d_model=256、FFN=1024，参数量与 GRU+attention 接近。

## 内容

```text
seq2seqlab/data.py       Multi30k 加载、分词、词表、collate
seq2seqlab/models.py     GRU/Attention/Transformer 模型与贪心解码
seq2seqlab/train.py      训练循环、warmup+cosine、早停
seq2seqlab/evaluate.py   测试集生成、BLEU/ROUGE-L、注意力图
run_seq2seq.py           一键训练与评测
score_bertscore.py       microsoft/deberta-large-mnli 的 BERTScore
make_report.py           用课程 LaTeX 模板生成 PDF
tests/                   词表、collate、前向与参数匹配测试
outputs/                 训练曲线、预测样例、注意力图、指标 JSON
```

## 环境与运行

推荐 Python 3.10+、PyTorch（CUDA 可选）：

```bash
python -m pip install -r requirements.txt
python run_seq2seq.py --model all
python score_bertscore.py
python -m pytest -q
```

数据直接从 HuggingFace 的 `bentrevett/multi30k` 读取，保持原始 train/valid/test 划分（29,000/1,014/1,000），不下载或修改数据集文件。随机种子固定为 42。

## 训练设置

- 词表仅从训练集构建，min_freq=2；德/英词表约 7.9k/5.9k。
- batch size=128，最大长度 100；AdamW、label smoothing=0.1、梯度裁剪 1.0、warmup 400 步后 cosine。
- GRU：emb=256、hidden=256、双向编码器；Transformer：d_model=256、4 层、4 头、FFN=1024。
- 以验证损失早停；测试集只用于最终 BLEU/ROUGE-L/BERTScore 评估。

## 主要结果

| 模型 | 参数量 (M) | 训练 (min) | Val loss | BLEU-1 | BLEU-2 | BLEU-4 | ROUGE-L | BERTScore |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GRU + attention | 12.86 | 5.7 | 2.969 | 56.5 | 42.4 | 26.3 | 63.6 | 78.2 |
| GRU (no attention) | 8.79 | 2.7 | 3.754 | 37.6 | 20.3 | 7.2 | 40.3 | 69.2 |
| Transformer | 12.42 | 8.5 | 2.936 | 55.5 | 40.3 | 23.0 | 60.8 | 76.8 |

BERTScore 固定使用 `microsoft/deberta-large-mnli` 默认参数；BLEU 使用 sacrebleu。注意力使 GRU 的 BLEU-4 从 7.2 提升到 26.3，是本次最显著的改进。

## 输出

`outputs/summary.json` 汇总三个模型的参数量、训练时间、验证损失与指标；每个模型子目录包含 `training.json`、`predictions.json`、`loss.png`、`metrics.json`，GRU+attention 还包含 `attention.png`。模型权重保存在本地 `outputs/*/model.pt`，按作业要求不进入提交压缩包。
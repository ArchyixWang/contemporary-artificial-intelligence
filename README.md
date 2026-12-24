# 当代人工智能实验五：多模态情感分析

姓名：王亦昕  学号：10245000462

- 课程仓库：https://github.com/ArchyixWang/contemporary-artificial-intelligence
- 实验五分支：https://github.com/ArchyixWang/contemporary-artificial-intelligence/tree/experiment-5

本实验对课程提供的图文配对数据进行 positive / negative / neutral 三分类。模型使用冻结的 CLIP ViT-B/32 提取 512 维图像与文本特征，再比较文本单模态、图像单模态、早期拼接、晚期融合和门控融合，并用分层 5 折交叉验证完成消融与测试集预测。

## 主要结果（5 折 OOF）

| 模型 | Accuracy | Macro-F1 | 5 折准确率标准差 |
| --- | --- | --- | --- |
| 文本（清洗） | 71.50% | 57.72% | 1.54% |
| 文本（原始） | 71.78% | 58.18% | 0.96% |
| 图像 | 72.48% | 60.00% | 0.54% |
| 早期拼接 | 75.70% | 61.65% | 1.04% |
| 晚期融合 | **76.13%** | **63.15%** | 0.97% |
| 门控融合 | 75.40% | 63.10% | 0.95% |

最终选用晚期融合：两个模态分别经过 MLP 分类头，再由可学习的 logit 权重融合。融合模型比最好的单模态（图像 72.48%）高 3.65 个百分点。测试集预测分布为 positive 327 / negative 164 / neutral 20。

## 代码结构

```text
multimodallab/
  data.py         读取 project5.zip、标签映射、文本清洗
  features.py     冻结 CLIP 图像/文本编码器，缓存 512-d 特征
  models.py       文本、图像、拼接、晚期、门控、交互融合模型
  train.py        分层 5 折训练、OOF 评估、测试集集成预测
run_lab5.py       一键运行全部消融实验并生成 test_without_label.txt
make_figures.py   生成流程图、消融图、混淆矩阵、误分类样例
make_report.py    生成实验报告
tests/            文本清洗、模型前向与测试文件格式测试
outputs/          summary.json、每模型 metrics.json/probs.npz、图表
test_without_label.txt  最终测试集预测文件
```

## 环境

Python 3.12；PyTorch 2.11；transformers 4.51；scikit-learn；NumPy；Matplotlib；Pillow。完整依赖见 `requirements.txt`。

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## 复现流程

将课程提供的 `project5.zip` 放在本目录的上一级（即工作区根目录），然后依次执行：

```bash
# 1. 提取并缓存 CLIP 特征（约 2 分钟，CUDA 可用）
python -m multimodallab.features --zip ../project5.zip --cache outputs/cache/features.npz

# 2. 5 折交叉验证与消融；最终输出 test_without_label.txt
python run_lab5.py --configs text_clean text_raw image concat late gated gated_balanced concat_balanced --epochs 60 --folds 5 --final-model late

# 3. 生成报告图表与 PDF
python make_figures.py
python make_report.py
```

可选扩展配置包括 `late_std`、`gated_std`、`interaction`、`interaction_std`、`late_512`，用于检验特征标准化、显式交互特征和更大隐层的影响。

## 数据与评测

原始数据包含 4,000 条训练样本（positive 2,388 / negative 1,193 / neutral 419）与 511 条无标签测试样本；不重新划分原始 train/test，只在训练集内部做分层 5 折。每折训练 80% 验证 20%，报告汇总 4,000 条 OOF 预测。模型使用 LayerNorm、Dropout、AdamW、cosine 学习率和按验证损失早停；测试集使用 5 折模型的概率平均。

文本清洗去除 URL、RT 前缀和 @mention；对照实验显示保留原始文本略优（71.78% 对 71.50%），说明 RT、话题标签和原始风格本身含有情感线索。类别加权版本将 neutral 召回率从 27.2% 提升到 62.8%，但整体准确率降至 68.93%，因此最终模型未使用类别权重。

## 参考

- Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML, 2021.
- Baltrušaitis et al. Multimodal Machine Learning: A Survey and Taxonomy. TPAMI, 2019.
- 课程实验五要求与数据集。
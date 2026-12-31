# 基于深度学习的文本分类系统设计（IMDB 电影评论情感分析）

- **代码仓库**：<https://github.com/zzwzhongwei1/imdb-sentiment-classification>
- **提交说明**：课程设计报告单独提交；本仓库只包含代码、配置、实验日志与结果文件，不包含报告正文、原始数据与模型权重（可由下述命令重新生成）。

综合课程设计 II —— 自然语言处理方向。本项目在 IMDB 电影评论数据集（二分类情感分析，0=负面，1=正面）上完成课程任务书中的全部 **7 项必做任务**：数据获取与预处理、TF-IDF + LR 基线模型、TextCNN / BiLSTM / GRU 三种深度模型、固定随机种子的可复现训练与日志、完整评估指标（Accuracy / Macro-F1 / 混淆矩阵 / ROC-AUC）以及可运行代码仓库与 README。选做部分已补充**自训练 Word2Vec / GloVe 词向量与表征消融实验代码**（见第 9 节），运行脚本后会生成对应的消融结果与对比表。

## 1. 必做任务与代码对应关系

| 任务书必做要求 | 对应实现 |
|---|---|
| 1. 数据获取、清洗、分词、划分、向量化 | `src/preprocess.py`；数据集说明见 `data/下载说明.md` 与 `results/logs/dataset_overview.md` |
| 2. TF-IDF + 逻辑回归（LR）基线 | `src/train.py` 中 `train_baseline()`；验证集手动选择正则化参数 C |
| 3. 至少两种深度模型 | `src/models.py`：TextCNN、BiLSTM、GRU（共 3 种）；`src/train.py` 中 `train_deep()` |
| 4. 训练/验证/测试划分、固定种子、实验日志 | `configs/config.yaml`（seed=42）；`src/utils.py` 固定全部随机种子；日志见 `results/logs/` |
| 5. Accuracy、Macro-F1、混淆矩阵、AUC/ROC、误差分析 | `src/evaluate.py` 输出 `results/metrics/` 与 `results/figures/`，并保存误分类样本 |
| 6. 详细项目报告 | 课程设计报告单独提交；本仓库保留核心代码与实验产物，报告正文与展示 PPT 不随仓库提交 |
| 7. 可运行代码仓库、README、requirements.txt、实验日志 | 本仓库全部文件，运行方式见下文 |

## 2. 项目结构

```text
D:\课程设计\
├── README.md                        # 项目说明与运行指南（本文件）
├── requirements.txt                 # Python 依赖
├── AI_USE.md                        # AI 使用声明
├── .gitignore
├── configs/
│   └── config.yaml                  # 全部超参数与路径配置
├── data/
│   ├── 下载说明.md                  # 数据集来源、结构、手动下载说明
│   ├── raw/                         # 原始数据（运行 preprocess 后自动下载）
│   └── processed/                   # 清洗后 CSV、TF-IDF 矩阵、序列数据、词表
├── notebooks/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── utils.py                     # 配置加载、随机种子、设备、系统信息、日志工具
│   ├── preprocess.py                # 数据获取、清洗、分词、划分、TF-IDF 与序列向量化
│   ├── models.py                    # TextCNN / BiLSTM / GRU 模型定义
│   ├── train.py                     # 基线模型与深度模型训练（早停、学习率调度、日志）
│   └── evaluate.py                  # 测试集最终评估、指标/图表/误分类样本/模型对比
└── results/
    ├── logs/                        # 实验日志、调试记录、误分类样本
    ├── models/                      # 最优模型权重与元信息
    ├── metrics/                     # 各模型评估指标 JSON 与模型对比表
    └── figures/                     # 训练曲线、混淆矩阵、ROC 曲线
```

## 3. 环境配置

本项目已在 Windows + Python 3.13 下验证，项目目录内置虚拟环境 `.venv`（已安装全部依赖）：

- Python 3.13.16
- PyTorch 2.16.0+cpu（CPU 版）
- scikit-learn 1.10.0、nltk 3.10.4、pandas 3.1.2、numpy 2.5.5、matplotlib 3.11.2

**在 VS Code 中使用**：打开 `D:\课程设计` 文件夹，按 `Ctrl+Shift+P` 选择 `Python: Select Interpreter`，选中：

```text
D:\课程设计\.venv\Scripts\python.exe
```

**如需在新机器重新创建环境**（PowerShell）：

```powershell
cd D:\课程设计
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# 建议先单独安装 CPU 版 PyTorch（约 200MB，无需显卡）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

> 若 PowerShell 提示“禁止运行脚本”，先执行 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`，或直接用 `D:\课程设计\.venv\Scripts\python.exe -m src.preprocess` 的方式运行。
>
> 若希望使用 GPU：安装对应 CUDA 版本的 PyTorch 即可，`configs/config.yaml` 中 `training.device: auto` 会自动使用 GPU（当前环境仅安装了 CPU 版）。

首次运行 `preprocess.py` 会自动下载 NLTK 的 `stopwords`、`punkt`、`punkt_tab` 资源；若下载失败，可手动执行：

```powershell
python -m nltk.downloader stopwords punkt punkt_tab
```

## 4. 运行步骤（PowerShell）

```powershell
cd D:\课程设计
.\.venv\Scripts\Activate.ps1

# 第 1 步：数据下载 + 清洗/分词 + 分层划分 + TF-IDF/序列向量化（约 13 分钟，首次含 84MB 数据下载与解压）
python -m src.preprocess

# 第 2 步：训练 TF-IDF + LR 基线（验证集选择 C）
python -m src.train --model baseline

# 第 3 步：训练深度模型（也可分别运行，或全部一起运行）
python -m src.train --model textcnn
python -m src.train --model bilstm
python -m src.train --model gru
# python -m src.train --model all

# 第 4 步：在测试集上进行最终评估（测试集只在这一步使用）
python -m src.evaluate --model all
```

调试时可临时覆盖训练轮数：`python -m src.train --model textcnn --epochs 2`；
指定设备：`python -m src.train --model bilstm --device cpu`。

## 5. 关键配置（`configs/config.yaml`）

- `seed: 42`：数据划分、模型初始化、DataLoader 打乱顺序统一固定随机种子；
- `data.val_ratio: 0.2`：官方训练集 25,000 条按类别分层切分为 train 20,000 / val 5,000，官方 test 25,000 条仅用于最终评估；
- 预处理：去 HTML 标签与标点特殊字符、小写化、NLTK 分词、去停用词（**保留否定词**，避免情感反转）、SnowballStemmer 词干提取；
- TF-IDF：`max_features=50000`、`ngram_range=(1,2)`、`min_df=2`，仅在训练集上 fit；
- 深度模型输入：训练集词表 28,740 词（`min_freq=2`，上限 30,000），序列截断/填充 `max_len=256`；
- 深度训练：AdamW（`lr=1e-3`，`weight_decay=1e-4`）、Dropout 0.5、`ReduceLROnPlateau` 学习率调度、早停（验证集损失连续 3 轮不下降即停止）、梯度裁剪 1.0。

## 6. 评估与日志文件说明

| 路径 | 内容 |
|---|---|
| `results/logs/experiment_log.jsonl` | 全局实验日志：每次预处理/训练的时间、随机种子、配置、验证指标、环境信息 |
| `results/logs/dataset_overview.md/.json` | 数据集概览：类别分布、划分比例、预处理说明、清洗示例 |
| `results/logs/baseline_train_log.csv` | 基线模型不同 C 值的验证集指标与耗时（调参记录） |
| `results/logs/{model}_train_log.csv` | 深度模型逐轮日志：lr、训练/验证损失、Accuracy、Macro-F1、AUC、耗时 |
| `results/logs/{model}_misclassified.csv` | 测试集误分类样本（原文、真实/预测标签、正类概率），用于误差分析 |
| `results/models/baseline_lr.joblib` / `baseline_meta.json` | 基线最优模型及元信息 |
| `results/models/{model}_best.pt` / `{model}_meta.json` | 深度模型最优权重（验证损失最低）及超参数/最佳指标 |
| `results/metrics/{model}_metrics.json` | 测试集 Accuracy、Macro-F1、Weighted-F1、ROC-AUC、混淆矩阵、分类报告 |
| `results/metrics/model_comparison.csv` | 全部模型测试集指标对比表 |
| `results/figures/{model}_training_curve.png` | 训练/验证损失与准确率曲线 |
| `results/figures/{model}_confusion_matrix.png` | 测试集混淆矩阵 |
| `results/figures/{model}_roc_curve.png`、`roc_comparison.png` | 单模型与多模型 ROC 曲线对比 |

## 7. 可复现性与防数据泄漏说明

1. **固定随机种子 42**：`random` / `numpy` / `torch` / `cudnn.deterministic`，DataLoader 使用独立 `torch.Generator` 固定打乱顺序；
2. **分层划分**：`train_test_split(..., stratify=label, random_state=42)`，正负样本比例保持一致；
3. **无数据泄漏**：TF-IDF 向量化器、深度模型词表、标签统计均只在训练集上 fit；验证集用于选择基线 C 值、早停与学习率调度；**测试集仅在 `src/evaluate.py` 中评估一次**；
4. **防过拟合**：Dropout、AdamW 权重衰减、梯度裁剪、`ReduceLROnPlateau` 学习率衰减、早停并保存验证损失最低的权重；
5. **实验记录**：每轮指标写入 CSV，每次运行追加写入 `experiment_log.jsonl` 并记录 Python/PyTorch/设备信息。

## 8. 当前实验结果（已实际运行，seed=42；测试集 25,000 条）

| 模型 | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| TF-IDF + LR（基线，C=10） | 0.8953 | 0.8953 | 0.8953 | 0.9619 |
| TextCNN | 0.8675 | 0.8674 | 0.8674 | 0.9440 |
| BiLSTM | 0.8572 | 0.8572 | 0.8572 | 0.9335 |
| GRU | 0.8486 | 0.8482 | 0.8482 | 0.9298 |

> 说明：在该数据规模下，TF-IDF（1-2 gram）+ LR 基线表现最强；三种深度模型（128 维词向量、从零训练、最多 8 轮）在验证集上较早过拟合（训练集准确率升至 0.93+ 后验证损失回升），最终测试成绩略低于基线。完整指标、混淆矩阵、ROC 曲线与误分类样本见 `results/` 目录，可用于报告中的结果对比与误差分析。

## 9. 选做：自训练 Word2Vec 词向量与表征消融实验

本选做围绕当前实验的核心问题展开：原有深度模型使用 128 维随机初始化词向量从零训练，在 20,000 条训练样本上较早过拟合。现在补充**自训练 Word2Vec 词向量**，在保持模型结构、数据划分、随机种子和训练超参数一致的前提下，对比：

- `random`：随机初始化词向量（即原 `textcnn` 结果）
- `frozen`：加载 Word2Vec 词向量，冻结 embedding 层
- `finetuned`：加载 Word2Vec 词向量，在训练中微调 embedding 层

词向量**仅在 `data/processed/train.csv` 的 `text_clean` 上训练**，验证集和测试集不参与；测试集仍只在最终 `evaluate` 阶段使用一次。

### 9.1 安装依赖

```powershell
cd D:\课程设计
.\.venv\Scripts\Activate.ps1
pip install gensim==4.4.0
```

也可以重新安装全部依赖：`pip install -r requirements.txt`。

### 9.2 一键运行（推荐，TextCNN）

```powershell
python -m src.embedding_ablation run --model textcnn --embedding word2vec
```

**VS Code 直接点运行按钮**：先选择解释器 `D:\课程设计\.venv\Scripts\python.exe`，然后打开 `src/embedding_ablation.py`，点击编辑器右上角的 `▷`（Run Python File）。不带参数时会自动执行 `run --model textcnn --embedding word2vec`，效果与上面命令相同；请确认打开的是整个 `D:\课程设计` 文件夹。不要直接点 `src/train.py` 或 `src/embeddings.py` 的运行按钮。

该命令会依次完成：

1. 在训练集上训练 Word2Vec（若尚未生成）；
2. 训练 `textcnn_word2vec_frozen` 和 `textcnn_word2vec_finetuned` 两个消融模型；
3. 在官方测试集上评估，并自动纳入原有 `textcnn_metrics.json` 作为 `random` 对照；
4. 生成消融对比表。

CPU 环境下 TextCNN 单次训练约 3–4 分钟，Word2Vec 约 1–3 分钟，整套流程约 8–12 分钟（实际取决于 CPU）。如果只想调试，可加 `--epochs 1`。

### 9.3 分步运行

```powershell
# 第 1 步：在训练集上训练 Word2Vec，构建 embedding 矩阵
python -m src.embedding_ablation prepare --method word2vec

# 第 2 步：分别训练冻结/微调变体（也可以 --mode both 一次训练两个）
python -m src.embedding_ablation train --model textcnn --embedding word2vec --mode frozen
python -m src.embedding_ablation train --model textcnn --embedding word2vec --mode finetuned

# 第 3 步：测试集最终评估 + 汇总对比表
python -m src.embedding_ablation evaluate --model textcnn --embedding word2vec
```

如果想对 BiLSTM 或 GRU 也做同样消融，把 `--model textcnn` 换成 `--model bilstm` 或 `--model gru` 即可；建议先以 TextCNN 为主完成一个模型，时间允许再扩展。

### 9.4 可选：GloVe 文件

如果老师希望看到 GloVe 对照，可下载 GloVe 文本文件（例如 `glove.6B.100d.txt`），然后运行：

```powershell
python -m src.embedding_ablation prepare --method glove --glove-path D:\path\glove.6B.100d.txt --tag glove
python -m src.embedding_ablation run --model textcnn --embedding glove
```

注意：GloVe 通常是外部预训练词向量，不是“自训练”；如果选做严格按“自训练”评分，请以 Word2Vec 为主，GloVe 可作为额外对照。GloVe 的向量维度（如 100）会被自动读取，不需要修改 `config.yaml` 中的 128。

### 9.5 输出文件

| 路径 | 内容 |
|---|---|
| `data/processed/embeddings/word2vec.model` | 训练好的 gensim Word2Vec 模型 |
| `data/processed/embeddings/word2vec_embedding.npy` | 与 `vocab.json` 对齐的 embedding 矩阵 |
| `data/processed/embeddings/word2vec_meta.json` | 词向量参数、覆盖率、来源与可复现信息 |
| `results/models/textcnn_word2vec_{frozen,finetuned}_best.pt` | 消融模型权重 |
| `results/models/textcnn_word2vec_{frozen,finetuned}_meta.json` | 消融模型元信息（含 best epoch、embed_dim、是否冻结等） |
| `results/logs/textcnn_word2vec_{frozen,finetuned}_train_log.csv` | 逐轮训练日志 |
| `results/figures/textcnn_word2vec_{frozen,finetuned}_training_curve.png` | 训练曲线 |
| `results/figures/textcnn_word2vec_{frozen,finetuned}_confusion_matrix.png` | 混淆矩阵 |
| `results/figures/textcnn_word2vec_{frozen,finetuned}_roc_curve.png` | ROC 曲线 |
| `results/logs/textcnn_word2vec_{frozen,finetuned}_misclassified.csv` | 误分类样本 |
| `results/metrics/textcnn_word2vec_{frozen,finetuned}_metrics.json` | 测试集指标 |
| `results/metrics/embedding_ablation_textcnn_word2vec.csv` | **随机 / 冻结 / 微调 三组对比表（报告直接用）** |

报告里建议重点回答三个问题：Word2Vec 相比随机初始化是否提升了 Accuracy/Macro-F1/AUC；冻结和微调哪个更好；提升（或未提升）的原因是什么，并结合训练曲线与误分类样本分析。

## 10. 常见问题

- **数据下载慢或失败**：按 `data/下载说明.md` 手动下载 `aclImdb_v1.tar.gz` 放到 `data/raw/` 并解压，再运行 `python -m src.preprocess`。
- **NLTK 报 LookupError**：执行 `python -m nltk.downloader stopwords punkt punkt_tab`。
- **重新生成预处理数据**：删除 `data/processed/` 后重新运行 `python -m src.preprocess`（原始数据保留在 `data/raw/`，不会重新下载）。
- **只评估某个模型**：`python -m src.evaluate --model textcnn`。
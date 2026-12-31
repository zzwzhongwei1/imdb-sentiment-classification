# 数据集概览与预处理说明

- **数据集**：IMDB Movie Reviews（aclImdb_v1），二分类情感分析，0=负面，1=正面
- **随机种子**：42
- **划分方式**：官方训练集（25,000 条）按类别分层划分 train/val（val_ratio=0.2）；
  官方测试集（25,000 条）作为 test，仅在最终评估时使用一次，避免数据泄漏。

## 1. 样本量与划分比例

| 划分 | 样本数 | 负面(0) | 正面(1) | 占总样本比例 |
|---|---:|---:|---:|---:|
| train | 20000 | 10000 | 10000 | 40.0% |
| val | 5000 | 2500 | 2500 | 10.0% |
| test | 25000 | 12500 | 12500 | 50.0% |

## 2. 预处理流程

1. 去除 HTML 标签（如 `<br />`）并反转义 HTML 实体；
2. 转为小写；去除标点符号与特殊字符；
3. NLTK `word_tokenize` 分词；
4. 去除 NLTK 英文停用词（保留 not/no/never 等否定词，避免情感反转）；
5. `SnowballStemmer("english")` 词干提取，输出以空格分隔的词元串。

## 3. 向量化结果

- **TF-IDF**（仅训练集 fit）：词表 50000，ngram=[1, 2]，
  max_features=50000，min_df=2；
  train [20000, 50000]，val [5000, 50000]，test [25000, 50000]。
- **词表 + 序列**（仅训练集统计）：词表 28740（min_freq=2，
  上限 30000），max_len=256，
  训练集词覆盖 99.31%；
  train [20000, 256]，val [5000, 256]，test [25000, 256]。

## 4. 清洗示例

| 标签 | 原始文本（截断） | 清洗后词元 |
|---|---|---|
| 1 | Many reviews I've read reveals that most people tend to like Part One better than Part Two. I feel exactly the opposite. Part One played around a bit much with trying to find different ways of showing Che Guevara's personality through different types of film stock, different locations, and cutting b... | mani review i'v read reveal peopl tend like part one better part two feel exact opposit part one play around bit much tri find differ way show che guevara person differ type film stock differ locat cut back forth interview cuban revolut part structur fine somewhat distract part two che enter bolivia... |
| 0 | The effect achieved in this story about a psychiatrist who becomes involved with con artists is so mannered that I have to assume that that was the desired intent. The sets are artificial and at no time did I not feel that I was watching a movie. It seemed like the actors were just reading their lin... | effect achiev stori psychiatrist becom involv con artist manner assum desir intent set artifici no time not feel watch movi seem like actor read line rather respond one anoth film element earli film noir except color approach exagger almost conclud parodi genr given present no appeal least expect en... |
| 1 | I really enjoyed the performances of the main cast. Emma Lung is courageous and interesting. The director has developed performances where the characters are not one dimensional. A complex story with the changing between eras. Also appreciated the underlying story of the unions losing power and the ... | realli enjoy perform main cast emma lung courag interest director develop perform charact not one dimension complex stori chang era also appreci under stori union lose power effect larg employ close small town not agre comment older man attract mani relationship older men younger women without male ... |

"""数据获取、清洗、分词、分层划分与向量化（IMDB 电影评论二分类）。"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# 支持 `python -m src.preprocess` 与 `python src/preprocess.py` 两种运行方式
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import (
    append_jsonl,
    ensure_dir,
    get_dirs,
    get_system_info,
    load_config,
    resolve_path,
    save_json,
    set_seed,
)

# 情感分析中保留的否定词（避免 "not good" 变成 "good" 导致语义反转）
NEGATIONS = {
    "no", "nor", "not", "never", "none", "cannot", "n't",
    "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't", "didn't",
    "won't", "wouldn't", "can't", "couldn't", "shouldn't",
    "haven't", "hasn't", "hadn't", "ain't",
}

# NLTK 资源下载失败时的兜底停用词（保证离线也能运行）
FALLBACK_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "now", "of", "off", "on", "once", "only",
    "or", "other", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "you", "your", "yours", "yourself", "yourselves",
}


def _download_with_progress(url: str, dest: Path) -> None:
    """流式下载并显示进度条。"""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        chunk_size = 1024 * 256
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc="下载 aclImdb_v1.tar.gz"
        ) as bar:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                bar.update(len(chunk))


def download_and_extract(raw_dir: Path, url: str) -> Path:
    """下载并解压 IMDB 数据集，返回 aclImdb 目录。"""
    imdb_dir = raw_dir / "aclImdb"
    if (imdb_dir / "train" / "pos").exists() and (imdb_dir / "test" / "neg").exists():
        print(f"[数据] 已存在解压后的数据集: {imdb_dir}")
        return imdb_dir

    ensure_dir(raw_dir)
    archive = raw_dir / "aclImdb_v1.tar.gz"
    min_size = 80_000_000  # 完整压缩包约 84 MB，小于该值视为未下载完成
    if not archive.exists() or archive.stat().st_size < min_size:
        print(f"[数据] 开始下载 IMDB 数据集: {url}")
        _download_with_progress(url, archive)
    else:
        print(f"[数据] 已存在压缩包: {archive}")

    print("[数据] 正在解压 ...")
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(path=raw_dir, filter="data")
        except TypeError:  # Python < 3.12 不支持 filter 参数
            tar.extractall(path=raw_dir)

    if not (imdb_dir / "train" / "pos").exists():
        raise RuntimeError(f"解压后未找到预期目录: {imdb_dir / 'train' / 'pos'}")
    print(f"[数据] 解压完成: {imdb_dir}")
    return imdb_dir


def load_imdb_split(imdb_dir: Path, split: str) -> pd.DataFrame:
    """读取 aclImdb 的某个划分（train / test），标签 1=正面(pos)，0=负面(neg)。"""
    records: list[tuple[str, int]] = []
    for label, folder in ((1, "pos"), (0, "neg")):
        folder_path = imdb_dir / split / folder
        files = sorted(
            folder_path.glob("*.txt"),
            key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem),
        )
        for fp in tqdm(files, desc=f"读取 {split}/{folder}", leave=False):
            text = fp.read_text(encoding="utf-8", errors="ignore").strip()
            records.append((text, label))
    return pd.DataFrame(records, columns=["text", "label"])


def ensure_nltk_data() -> bool:
    """检查并自动下载 NLTK 所需资源；全部可用返回 True。"""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("tokenizers/punkt", "punkt"),
    ]
    ok = True
    for resource_path, package in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception as exc:  # 网络受限时不阻塞，后续走兜底逻辑
                print(f"[警告] NLTK 资源 {package} 下载失败: {exc}")
                ok = False
    return ok


class TextPreprocessor:
    """文本清洗：小写化、去标点/特殊字符、分词、去停用词、词干提取。"""

    def __init__(
        self,
        remove_stopwords: bool = True,
        keep_negations: bool = True,
        stemming: bool = True,
    ) -> None:
        self.remove_stopwords = remove_stopwords
        self.keep_negations = keep_negations
        self.stemming = stemming
        self.stop_words: set[str] = set()
        if remove_stopwords:
            try:
                from nltk.corpus import stopwords

                self.stop_words = set(stopwords.words("english"))
            except Exception:
                self.stop_words = set(FALLBACK_STOPWORDS)
            if keep_negations:
                self.stop_words -= NEGATIONS

        self.stemmer = None
        if stemming:
            from nltk.stem import SnowballStemmer

            self.stemmer = SnowballStemmer("english")

    def clean(self, text: str) -> str:
        # 1) 去 HTML 标签（IMDB 中常见 <br />）并反转义 HTML 实体
        text = re.sub(r"<[^>]+>", " ", text)
        text = html.unescape(text)
        # 2) 小写化
        text = text.lower()
        # 3) 去标点和特殊字符，仅保留字母、数字、空白和英文撇号
        text = re.sub(r"[^a-z0-9'\s]", " ", text)
        # 4) 分词（优先 NLTK word_tokenize，失败时用正则兜底）
        try:
            tokens = nltk.word_tokenize(text)
        except Exception:
            tokens = re.findall(r"[a-z0-9']+", text)

        results: list[str] = []
        for tok in tokens:
            tok = tok.strip("'")
            if not tok:
                continue
            if tok in self.stop_words:
                continue
            if len(tok) < 2 and not tok.isdigit():
                continue
            if self.stemmer is not None:
                tok = self.stemmer.stem(tok)
            results.append(tok)
        return " ".join(results)


def clean_series(series: pd.Series, preprocessor: TextPreprocessor, desc: str) -> list[str]:
    return [preprocessor.clean(t) for t in tqdm(series.tolist(), desc=desc, ncols=100)]


def build_vocab_and_sequences(
    train_texts: list[str],
    val_texts: list[str],
    test_texts: list[str],
    min_freq: int,
    max_vocab_size: int,
    max_len: int,
) -> tuple[dict[str, int], dict[str, np.ndarray], float]:
    """仅基于训练集构建词表，再把三个划分编码为等长整数序列。"""
    counter: Counter[str] = Counter()
    for text in train_texts:
        counter.update(text.split())

    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
    for word, freq in counter.most_common():
        if freq < min_freq:
            break
        if len(vocab) >= max_vocab_size:
            break
        vocab[word] = len(vocab)

    total_tokens = sum(counter.values())
    known_tokens = sum(freq for word, freq in counter.items() if word in vocab)
    coverage = known_tokens / total_tokens if total_tokens else 0.0

    def encode(texts: list[str]) -> np.ndarray:
        arr = np.zeros((len(texts), max_len), dtype=np.int32)
        for i, text in enumerate(texts):
            ids = [vocab.get(w, 1) for w in text.split()[:max_len]]
            if ids:
                arr[i, : len(ids)] = ids
        return arr

    arrays = {
        "X_train": encode(train_texts),
        "X_val": encode(val_texts),
        "X_test": encode(test_texts),
    }
    return vocab, arrays, coverage


def _label_dist(df: pd.DataFrame) -> dict:
    neg = int((df["label"] == 0).sum())
    pos = int((df["label"] == 1).sum())
    return {"total": int(len(df)), "negative": neg, "positive": pos}


def main() -> None:
    parser = argparse.ArgumentParser(description="IMDB 数据获取、预处理与向量化")
    parser.add_argument("--config", default="configs/config.yaml", help="配置文件路径")
    args = parser.parse_args()

    start_time = time.time()
    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)
    dirs = get_dirs(cfg)
    ensure_nltk_data()

    imdb_dir = download_and_extract(dirs["data_raw"], cfg["data"]["download_url"])
    train_full = load_imdb_split(imdb_dir, "train")
    test_df = load_imdb_split(imdb_dir, "test")

    val_ratio = float(cfg["data"]["val_ratio"])
    train_df, val_df = train_test_split(
        train_full,
        test_size=val_ratio,
        stratify=train_full["label"],
        random_state=seed,
        shuffle=True,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(
        f"[划分] train={len(train_df)}  val={len(val_df)}  test={len(test_df)} "
        f"(seed={seed}, val_ratio={val_ratio}, 测试集为官方 test 划分，仅最终评估使用)"
    )

    pcfg = cfg["preprocess"]
    preprocessor = TextPreprocessor(
        remove_stopwords=pcfg.get("remove_stopwords", True),
        keep_negations=pcfg.get("keep_negations", True),
        stemming=pcfg.get("stemming", True),
    )
    for df, name in ((train_df, "清洗 train"), (val_df, "清洗 val"), (test_df, "清洗 test")):
        df["text_clean"] = clean_series(df["text"], preprocessor, name)
        raw_words = df["text"].str.split().str.len().mean()
        clean_words = df["text_clean"].str.split().str.len().replace(0, np.nan).mean()
        print(f"[清洗] {name}: 平均词数 {raw_words:.1f} -> {clean_words:.1f}")

    # 保存清洗后的数据（保留原文 text 便于误差分析展示）
    processed_dir = dirs["data_processed"]
    train_df.to_csv(processed_dir / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(processed_dir / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(processed_dir / "test.csv", index=False, encoding="utf-8")
    print(f"[保存] 清洗后数据已写入 {processed_dir}")

    tfidf_cfg = pcfg["tfidf"]
    vectorizer = TfidfVectorizer(
        max_features=int(tfidf_cfg["max_features"]),
        ngram_range=tuple(tfidf_cfg["ngram_range"]),
        min_df=int(tfidf_cfg["min_df"]),
        sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
        token_pattern=r"(?u)\b\w+\b",
    )
    X_train_tfidf = vectorizer.fit_transform(train_df["text_clean"])
    X_val_tfidf = vectorizer.transform(val_df["text_clean"])
    X_test_tfidf = vectorizer.transform(test_df["text_clean"])
    sp.save_npz(processed_dir / "tfidf_train.npz", X_train_tfidf)
    sp.save_npz(processed_dir / "tfidf_val.npz", X_val_tfidf)
    sp.save_npz(processed_dir / "tfidf_test.npz", X_test_tfidf)
    joblib.dump(vectorizer, processed_dir / "tfidf_vectorizer.joblib")
    print(
        f"[TF-IDF] 词表大小={len(vectorizer.vocabulary_)}  "
        f"train={X_train_tfidf.shape}  val={X_val_tfidf.shape}  test={X_test_tfidf.shape}"
    )

    vocab, seq_arrays, coverage = build_vocab_and_sequences(
        train_df["text_clean"].tolist(),
        val_df["text_clean"].tolist(),
        test_df["text_clean"].tolist(),
        min_freq=int(pcfg["min_freq"]),
        max_vocab_size=int(pcfg["max_vocab_size"]),
        max_len=int(pcfg["max_len"]),
    )
    save_json(processed_dir / "vocab.json", vocab)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    y_val = val_df["label"].to_numpy(dtype=np.int64)
    y_test = test_df["label"].to_numpy(dtype=np.int64)
    np.savez_compressed(
        processed_dir / "dl_data.npz",
        X_train=seq_arrays["X_train"],
        y_train=y_train,
        X_val=seq_arrays["X_val"],
        y_val=y_val,
        X_test=seq_arrays["X_test"],
        y_test=y_test,
    )
    print(
        f"[序列] 词表大小={len(vocab)}  max_len={pcfg['max_len']}  "
        f"训练集词覆盖={coverage:.2%}  train={seq_arrays['X_train'].shape}"
    )

    stats = {
        "dataset": "IMDB Movie Reviews (aclImdb_v1)",
        "task": "二分类情感分析 (0=negative, 1=positive)",
        "seed": seed,
        "splits": {
            "train": _label_dist(train_df),
            "val": _label_dist(val_df),
            "test": _label_dist(test_df),
        },
        "preprocess": {
            "html_tag_removal": True,
            "lowercase": bool(pcfg.get("lowercase", True)),
            "remove_punctuation_special_chars": True,
            "tokenizer": "NLTK word_tokenize",
            "remove_stopwords": bool(pcfg.get("remove_stopwords", True)),
            "keep_negations": bool(pcfg.get("keep_negations", True)),
            "stemming": f"SnowballStemmer(english)" if pcfg.get("stemming", True) else None,
            "min_freq": int(pcfg["min_freq"]),
            "max_vocab_size": int(pcfg["max_vocab_size"]),
            "max_len": int(pcfg["max_len"]),
        },
        "tfidf": {
            "max_features": int(tfidf_cfg["max_features"]),
            "ngram_range": list(tfidf_cfg["ngram_range"]),
            "min_df": int(tfidf_cfg["min_df"]),
            "sublinear_tf": bool(tfidf_cfg.get("sublinear_tf", True)),
            "vocabulary_size": len(vectorizer.vocabulary_),
            "train_shape": list(X_train_tfidf.shape),
            "val_shape": list(X_val_tfidf.shape),
            "test_shape": list(X_test_tfidf.shape),
        },
        "sequences": {
            "vocab_size": len(vocab),
            "max_len": int(pcfg["max_len"]),
            "train_vocab_coverage": round(coverage, 4),
            "train_shape": list(seq_arrays["X_train"].shape),
            "val_shape": list(seq_arrays["X_val"].shape),
            "test_shape": list(seq_arrays["X_test"].shape),
        },
        "samples": [
            {
                "raw": train_df["text"].iloc[i][:300],
                "clean": train_df["text_clean"].iloc[i],
                "label": int(train_df["label"].iloc[i]),
            }
            for i in range(min(3, len(train_df)))
        ],
    }
    save_json(dirs["logs"] / "dataset_overview.json", stats)

    def _split_table_row(name: str, d: dict, total: int) -> str:
        ratio = d["total"] / total * 100
        return f"| {name} | {d['total']} | {d['negative']} | {d['positive']} | {ratio:.1f}% |"

    total_all = sum(d["total"] for d in stats["splits"].values())
    md = f"""# 数据集概览与预处理说明

- **数据集**：IMDB Movie Reviews（aclImdb_v1），二分类情感分析，0=负面，1=正面
- **随机种子**：{seed}
- **划分方式**：官方训练集（25,000 条）按类别分层划分 train/val（val_ratio={val_ratio}）；
  官方测试集（25,000 条）作为 test，仅在最终评估时使用一次，避免数据泄漏。

## 1. 样本量与划分比例

| 划分 | 样本数 | 负面(0) | 正面(1) | 占总样本比例 |
|---|---:|---:|---:|---:|
{_split_table_row("train", stats["splits"]["train"], total_all)}
{_split_table_row("val", stats["splits"]["val"], total_all)}
{_split_table_row("test", stats["splits"]["test"], total_all)}

## 2. 预处理流程

1. 去除 HTML 标签（如 `<br />`）并反转义 HTML 实体；
2. 转为小写；去除标点符号与特殊字符；
3. NLTK `word_tokenize` 分词；
4. 去除 NLTK 英文停用词（保留 not/no/never 等否定词，避免情感反转）；
5. `SnowballStemmer("english")` 词干提取，输出以空格分隔的词元串。

## 3. 向量化结果

- **TF-IDF**（仅训练集 fit）：词表 {stats["tfidf"]["vocabulary_size"]}，ngram={stats["tfidf"]["ngram_range"]}，
  max_features={stats["tfidf"]["max_features"]}，min_df={stats["tfidf"]["min_df"]}；
  train {stats["tfidf"]["train_shape"]}，val {stats["tfidf"]["val_shape"]}，test {stats["tfidf"]["test_shape"]}。
- **词表 + 序列**（仅训练集统计）：词表 {stats["sequences"]["vocab_size"]}（min_freq={stats["preprocess"]["min_freq"]}，
  上限 {stats["preprocess"]["max_vocab_size"]}），max_len={stats["sequences"]["max_len"]}，
  训练集词覆盖 {coverage:.2%}；
  train {stats["sequences"]["train_shape"]}，val {stats["sequences"]["val_shape"]}，test {stats["sequences"]["test_shape"]}。

## 4. 清洗示例

| 标签 | 原始文本（截断） | 清洗后词元 |
|---|---|---|
"""
    for s in stats["samples"]:
        raw = s["raw"].replace("|", "\\|").replace("\n", " ")
        md += f"| {s['label']} | {raw}... | {s['clean'][:300]}... |\n"
    (dirs["logs"] / "dataset_overview.md").write_text(md, encoding="utf-8")

    record = {
        "stage": "preprocess",
        "seed": seed,
        "duration_sec": round(time.time() - start_time, 2),
        "splits": stats["splits"],
        "tfidf_shape": stats["tfidf"]["train_shape"],
        "vocab_size": stats["sequences"]["vocab_size"],
        "system": get_system_info(),
    }
    append_jsonl(dirs["logs"] / "experiment_log.jsonl", record)
    print(f"[完成] 预处理耗时 {record['duration_sec']}s，概览已保存: {dirs['logs'] / 'dataset_overview.md'}")


if __name__ == "__main__":
    main()
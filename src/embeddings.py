"""词向量训练/加载与词表嵌入矩阵构建。"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import save_json


def load_vocab(processed_dir: Path) -> dict[str, int]:
    vocab_path = processed_dir / "vocab.json"
    if not vocab_path.exists():
        raise FileNotFoundError(
            f"未找到词表文件: {vocab_path}，请先运行 `python -m src.preprocess`"
        )
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    return {str(k): int(v) for k, v in vocab.items()}


def load_train_texts(processed_dir: Path) -> list[str]:
    """读取训练集清洗后文本（text_clean），不读取验证集和测试集。"""
    train_csv = processed_dir / "train.csv"
    if not train_csv.exists():
        raise FileNotFoundError(
            f"未找到训练数据: {train_csv}，请先运行 `python -m src.preprocess`"
        )
    df = pd.read_csv(train_csv, usecols=["text_clean"])
    texts = df["text_clean"].fillna("").astype(str).tolist()
    if not texts:
        raise RuntimeError("训练集为空，无法训练词向量")
    return texts


def _build_matrix_from_vectors(
    vocab: dict[str, int],
    vector_getter,
    embed_dim: int,
    seed: int = 42,
    init_std: float = 0.05,
) -> tuple[np.ndarray, int, int]:
    """初始化矩阵并用 vector_getter(word) -> vector|None 填充。

    返回 (matrix, covered_words, total_content_words)。
    """
    if not vocab:
        raise ValueError("词表为空")
    size = max(len(vocab), max(vocab.values()) + 1)
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, init_std, size=(size, embed_dim)).astype(np.float32)
    matrix[vocab.get("<pad>", 0)] = 0.0  # <pad> 必须为零向量

    covered = 0
    total_content = 0
    covered_ids: list[int] = []
    for word, idx in vocab.items():
        if word in ("<pad>", "<unk>"):
            continue
        total_content += 1
        vec = vector_getter(word)
        if vec is not None:
            arr = np.asarray(vec, dtype=np.float32)
            if arr.shape != (embed_dim,):
                raise ValueError(
                    f"词向量维度不一致: 词 '{word}' 的维度为 {arr.shape}，期望 ({embed_dim},)"
                )
            matrix[idx] = arr
            covered += 1
            covered_ids.append(idx)

    # <unk> 用已覆盖词向量的均值初始化；没有覆盖词时保留随机初始化
    unk_idx = vocab.get("<unk>")
    if unk_idx is not None and covered_ids:
        matrix[unk_idx] = matrix[covered_ids].mean(axis=0)

    return matrix, covered, total_content


def train_word2vec_embedding(
    processed_dir: Path,
    embedding_dir: Path,
    tag: str = "word2vec",
    vector_size: int = 128,
    window: int = 5,
    min_count: int = 2,
    sg: int = 1,
    negative: int = 5,
    epochs: int = 10,
    workers: int = 1,
    seed: int = 42,
) -> dict:
    """在训练集文本上自训练 Word2Vec，并保存词向量模型、矩阵和元数据。"""
    try:
        from gensim.models import Word2Vec
    except ImportError as exc:
        raise RuntimeError(
            "未安装 gensim。请在项目虚拟环境中执行: "
            "`pip install gensim==4.4.0`（或 `pip install -r requirements.txt`）"
        ) from exc

    if workers != 1:
        logging.getLogger(__name__).warning(
            "Word2Vec workers=%s 时结果可能不完全可复现；若需严格复现请使用 workers=1",
            workers,
        )

    logging.getLogger(__name__).info(
        "读取训练集文本并分词（仅 train 划分）..."
    )
    texts = load_train_texts(processed_dir)
    sentences = [text.split() for text in texts if text.strip()]
    if not sentences:
        raise RuntimeError("训练集清洗后为空，无法训练 Word2Vec")
    corpus_tokens = sum(len(s) for s in sentences)

    logging.getLogger(__name__).info(
        "开始训练 Word2Vec: docs=%d tokens=%d vector_size=%d window=%d "
        "min_count=%d sg=%d negative=%d epochs=%d workers=%d seed=%d",
        len(sentences), corpus_tokens, vector_size, window, min_count, sg,
        negative, epochs, workers, seed,
    )
    start = time.time()
    model = Word2Vec(
        sentences=sentences,
        vector_size=int(vector_size),
        window=int(window),
        min_count=int(min_count),
        sg=int(sg),
        negative=int(negative),
        workers=int(workers),
        seed=int(seed),
        epochs=int(epochs),
    )
    train_sec = round(time.time() - start, 2)

    vocab = load_vocab(processed_dir)
    actual_dim = int(model.wv.vector_size)
    matrix, covered, total_content = _build_matrix_from_vectors(
        vocab=vocab,
        vector_getter=lambda w: model.wv[w] if w in model.wv else None,
        embed_dim=actual_dim,
        seed=seed,
    )

    embedding_dir.mkdir(parents=True, exist_ok=True)
    model_path = embedding_dir / f"{tag}.model"
    matrix_path = embedding_dir / f"{tag}_embedding.npy"
    meta_path = embedding_dir / f"{tag}_meta.json"

    model.save(str(model_path))
    np.save(matrix_path, matrix)

    meta = {
        "tag": tag,
        "method": "word2vec",
        "self_trained": True,
        "source_split": "train",
        "source_file": str(processed_dir / "train.csv"),
        "source_column": "text_clean",
        "vocab_file": str(processed_dir / "vocab.json"),
        "vocab_size": int(matrix.shape[0]),
        "vector_size": actual_dim,
        "coverage": round(covered / max(total_content, 1), 4),
        "covered_words": int(covered),
        "total_content_words": int(total_content),
        "corpus_documents": int(len(sentences)),
        "corpus_tokens": int(corpus_tokens),
        "word2vec_params": {
            "vector_size": int(vector_size),
            "window": int(window),
            "min_count": int(min_count),
            "sg": int(sg),
            "negative": int(negative),
            "epochs": int(epochs),
            "workers": int(workers),
            "seed": int(seed),
        },
        "train_time_sec": train_sec,
        "matrix_path": str(matrix_path),
        "model_path": str(model_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "Word2Vec 仅在训练集 train.csv 的 text_clean 上训练，"
            "验证集/测试集未参与词向量训练，无数据泄漏。"
        ),
    }
    save_json(meta_path, meta)
    logging.getLogger(__name__).info(
        "Word2Vec 训练完成: dim=%d, 词表覆盖率=%.2f%% (%d/%d), 矩阵=%s, 耗时=%.1fs",
        actual_dim, meta["coverage"] * 100, covered, total_content,
        tuple(matrix.shape), train_sec,
    )
    return meta


def load_glove_embedding(
    glove_path: Path,
    processed_dir: Path,
    embedding_dir: Path,
    tag: str = "glove",
    seed: int = 42,
) -> dict:
    """读取 GloVe 文本向量文件，并按项目词表构建 embedding 矩阵。"""
    glove_path = Path(glove_path)
    if not glove_path.exists():
        raise FileNotFoundError(f"未找到 GloVe 文件: {glove_path}")

    def _open():
        return open(glove_path, "r", encoding="utf-8", errors="ignore")

    # 第一遍：探测向量维度
    dim = None
    with _open() as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue  # 跳过空行或 `400000 50` 这样的头部
            dim = len(parts) - 1
            break
    if dim is None:
        raise ValueError(f"GloVe 文件格式无法识别（没有有效向量行）: {glove_path}")

    logging.getLogger(__name__).info(
        "读取 GloVe 文件: %s, 检测到维度=%d", glove_path, dim
    )
    vocab = load_vocab(processed_dir)
    needed = {w for w in vocab if w not in ("<pad>", "<unk>")}

    # 只保留词表需要的词，避免把整个 GloVe（40 万词）读入内存
    vectors: dict[str, np.ndarray] = {}
    with _open() as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != dim + 1:
                continue
            word = parts[0]
            if word in needed:
                key = word
            elif word.lower() in needed:
                key = word.lower()
            else:
                continue
            if key in vectors:
                continue
            try:
                vectors[key] = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                continue

    def getter(word: str):
        if word in vectors:
            return vectors[word]
        lower = word.lower()
        return vectors.get(lower)

    matrix, covered, total_content = _build_matrix_from_vectors(
        vocab=vocab,
        vector_getter=getter,
        embed_dim=dim,
        seed=seed,
    )

    embedding_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = embedding_dir / f"{tag}_embedding.npy"
    meta_path = embedding_dir / f"{tag}_meta.json"
    np.save(matrix_path, matrix)

    meta = {
        "tag": tag,
        "method": "glove",
        "self_trained": False,
        "source_split": "external_pretrained_file",
        "source_file": str(glove_path),
        "vocab_file": str(processed_dir / "vocab.json"),
        "vocab_size": int(matrix.shape[0]),
        "vector_size": int(dim),
        "coverage": round(covered / max(total_content, 1), 4),
        "covered_words": int(covered),
        "total_content_words": int(total_content),
        "matrix_path": str(matrix_path),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "GloVe 为外部预训练词向量，非自训练；构建矩阵时只使用词表做映射，"
            "验证集/测试集未参与。"
        ),
    }
    save_json(meta_path, meta)
    logging.getLogger(__name__).info(
        "GloVe 矩阵构建完成: dim=%d, 词表覆盖率=%.2f%% (%d/%d), 矩阵=%s",
        dim, meta["coverage"] * 100, covered, total_content, tuple(matrix.shape),
    )
    return meta


def load_embedding_artifact(
    embedding_dir: Path,
    tag: str = "word2vec",
) -> tuple[np.ndarray, dict, Path, Path]:
    """读取已准备好的嵌入矩阵和元数据。"""
    matrix_path = embedding_dir / f"{tag}_embedding.npy"
    meta_path = embedding_dir / f"{tag}_meta.json"
    if not matrix_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"未找到词向量产物 {matrix_path} 或 {meta_path}。\n"
            f"请先运行: python -m src.embedding_ablation prepare --method word2vec --tag {tag}\n"
            f"（或使用 `run` 命令自动准备）"
        )
    matrix = np.load(matrix_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return matrix, meta, matrix_path, meta_path
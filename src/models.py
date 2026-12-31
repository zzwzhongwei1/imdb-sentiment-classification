"""深度文本分类模型：TextCNN、BiLSTM、GRU（PyTorch 实现）。"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_embedding(
    vocab_size: int,
    embed_dim: int,
    padding_idx: int = 0,
    embedding_matrix: np.ndarray | torch.Tensor | None = None,
    freeze_embeddings: bool = False,
) -> nn.Embedding:
    """创建 embedding 层；如提供矩阵则拷贝权重，并按需冻结。"""
    matrix = None
    if embedding_matrix is not None:
        matrix = torch.as_tensor(embedding_matrix, dtype=torch.float32)
        if matrix.ndim != 2:
            raise ValueError(f"embedding_matrix 必须是二维矩阵，当前形状: {tuple(matrix.shape)}")
        if matrix.shape[0] != vocab_size:
            raise ValueError(
                f"embedding_matrix 行数 {matrix.shape[0]} 与词表大小 {vocab_size} 不一致"
            )
        embed_dim = int(matrix.shape[1])

    emb = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
    if matrix is not None:
        with torch.no_grad():
            emb.weight.copy_(matrix)
    if freeze_embeddings:
        emb.weight.requires_grad_(False)
    return emb


class TextCNN(nn.Module):
    """TextCNN：多尺寸一维卷积 + 全局最大池化（Kim, 2014）。"""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        num_filters: int = 100,
        kernel_sizes: tuple[int, ...] | list[int] = (3, 4, 5),
        dropout: float = 0.5,
        num_classes: int = 2,
        padding_idx: int = 0,
        embedding_matrix: np.ndarray | torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.embedding = _build_embedding(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            padding_idx=padding_idx,
            embedding_matrix=embedding_matrix,
            freeze_embeddings=freeze_embeddings,
        )
        actual_embed_dim = self.embedding.embedding_dim
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(actual_embed_dim, num_filters, kernel_size=k, padding=(k - 1) // 2)
                for k in kernel_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x).transpose(1, 2)  # [B, E, L]
        features = [F.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        hidden = self.dropout(torch.cat(features, dim=1))
        return self.fc(hidden)


class _RNNClassifier(nn.Module):
    """LSTM / GRU 通用封装：词嵌入 -> 循环层 -> 掩码平均池化 -> 全连接。"""

    def __init__(
        self,
        rnn_cls: type[nn.RNNBase],
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.5,
        bidirectional: bool = True,
        num_classes: int = 2,
        padding_idx: int = 0,
        embedding_matrix: np.ndarray | torch.Tensor | None = None,
        freeze_embeddings: bool = False,
    ) -> None:
        super().__init__()
        self.padding_idx = padding_idx
        self.embedding = _build_embedding(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            padding_idx=padding_idx,
            embedding_matrix=embedding_matrix,
            freeze_embeddings=freeze_embeddings,
        )
        actual_embed_dim = self.embedding.embedding_dim
        self.rnn = rnn_cls(
            input_size=actual_embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * (2 if bidirectional else 1), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.rnn(emb)  # [B, L, H * directions]
        mask = (x != self.padding_idx).unsqueeze(-1).float()  # [B, L, 1]
        lengths = mask.sum(dim=1).clamp(min=1.0)
        pooled = (out * mask).sum(dim=1) / lengths
        return self.fc(self.dropout(pooled))


class BiLSTM(_RNNClassifier):
    def __init__(self, vocab_size: int, **kwargs) -> None:
        kwargs.setdefault("bidirectional", True)
        super().__init__(nn.LSTM, vocab_size, **kwargs)


class GRUClassifier(_RNNClassifier):
    def __init__(self, vocab_size: int, **kwargs) -> None:
        kwargs.setdefault("bidirectional", False)
        super().__init__(nn.GRU, vocab_size, **kwargs)


def build_model(
    model_name: str,
    vocab_size: int,
    cfg: dict,
    embedding_matrix: np.ndarray | torch.Tensor | None = None,
    freeze_embeddings: bool = False,
    embed_dim_override: int | None = None,
) -> nn.Module:
    """根据配置构建深度模型。

    Args:
        model_name: textcnn / bilstm / gru。
        vocab_size: 词表大小。
        cfg: 全局配置。
        embedding_matrix: 可选预训练/自训练词向量矩阵，形状 [vocab_size, dim]。
        freeze_embeddings: 是否冻结 embedding 层参数。
        embed_dim_override: 可选 embedding 维度覆盖（评估时用于匹配 checkpoint 形状）。
    """
    mcfg = cfg["models"][model_name]
    if embedding_matrix is not None:
        actual_embed_dim = int(embedding_matrix.shape[1])
    elif embed_dim_override is not None:
        actual_embed_dim = int(embed_dim_override)
    else:
        actual_embed_dim = int(mcfg.get("embed_dim", 128))

    if model_name == "textcnn":
        return TextCNN(
            vocab_size=vocab_size,
            embed_dim=actual_embed_dim,
            num_filters=mcfg.get("num_filters", 100),
            kernel_sizes=tuple(mcfg.get("kernel_sizes", [3, 4, 5])),
            dropout=mcfg.get("dropout", 0.5),
            embedding_matrix=embedding_matrix,
            freeze_embeddings=freeze_embeddings,
        )
    if model_name == "bilstm":
        return BiLSTM(
            vocab_size=vocab_size,
            embed_dim=actual_embed_dim,
            hidden_dim=mcfg.get("hidden_dim", 128),
            num_layers=mcfg.get("num_layers", 1),
            dropout=mcfg.get("dropout", 0.5),
            bidirectional=mcfg.get("bidirectional", True),
            embedding_matrix=embedding_matrix,
            freeze_embeddings=freeze_embeddings,
        )
    if model_name == "gru":
        return GRUClassifier(
            vocab_size=vocab_size,
            embed_dim=actual_embed_dim,
            hidden_dim=mcfg.get("hidden_dim", 128),
            num_layers=mcfg.get("num_layers", 1),
            dropout=mcfg.get("dropout", 0.5),
            bidirectional=mcfg.get("bidirectional", False),
            embedding_matrix=embedding_matrix,
            freeze_embeddings=freeze_embeddings,
        )
    raise ValueError(f"未知深度模型: {model_name}（可选: textcnn, bilstm, gru）")
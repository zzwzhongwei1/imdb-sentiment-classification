"""模型训练脚本：TF-IDF+LR 基线与 TextCNN / BiLSTM / GRU 深度模型。"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # 无界面绘图后端
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import build_model
from src.utils import (
    append_jsonl,
    get_device,
    get_dirs,
    get_system_info,
    load_config,
    save_json,
    set_seed,
)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """二分类评估指标：Accuracy、Macro-F1、ROC-AUC（阈值 0.5）。"""
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def train_baseline(cfg: dict, dirs: dict, seed: int) -> dict:
    print("\n" + "=" * 70)
    print("训练基线模型：TF-IDF + Logistic Regression")
    print("=" * 70)
    start_time = time.time()
    set_seed(seed)
    processed = dirs["data_processed"]

    X_train = sp.load_npz(processed / "tfidf_train.npz")
    X_val = sp.load_npz(processed / "tfidf_val.npz")
    labels = np.load(processed / "dl_data.npz")
    y_train, y_val = labels["y_train"], labels["y_val"]

    bcfg = cfg["models"]["baseline"]
    candidates = [float(c) for c in bcfg["C_candidates"]]
    max_iter = int(bcfg.get("max_iter", 1000))

    rows = []
    best = None
    # scikit-learn 1.10 起提示用 alpha 替代 C，这里沿用通用参数 C，忽略该 FutureWarning
    warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)
    for C in candidates:
        t0 = time.time()
        clf = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs", random_state=seed)
        clf.fit(X_train, y_train)
        train_acc = float(accuracy_score(y_train, clf.predict(X_train)))
        val_prob = clf.predict_proba(X_val)[:, 1]
        val_metrics = compute_metrics(y_val, val_prob)
        row = {
            "C": C,
            "train_accuracy": train_acc,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_roc_auc": val_metrics["roc_auc"],
            "fit_time_sec": round(time.time() - t0, 2),
        }
        rows.append(row)
        print(
            f"[基线] C={C:<5} train_acc={train_acc:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} val_auc={val_metrics['roc_auc']:.4f} "
            f"({row['fit_time_sec']}s)"
        )
        if best is None or (row["val_macro_f1"], row["val_roc_auc"]) > (
            best["val_macro_f1"],
            best["val_roc_auc"],
        ):
            best = {**row, "estimator": clf}

    # 保存调参/训练日志与最优模型
    log_df = pd.DataFrame(rows)
    log_csv = dirs["logs"] / "baseline_train_log.csv"
    log_df.to_csv(log_csv, index=False, encoding="utf-8")
    joblib.dump(best["estimator"], dirs["models"] / "baseline_lr.joblib")

    best_val = {
        "accuracy": best["val_accuracy"],
        "macro_f1": best["val_macro_f1"],
        "roc_auc": best["val_roc_auc"],
    }
    meta = {
        "model": "baseline",
        "model_type": "TfidfVectorizer + LogisticRegression",
        "C": best["C"],
        "max_iter": max_iter,
        "solver": "lbfgs",
        "seed": seed,
        "selected_by": "val_macro_f1",
        "C_candidates": candidates,
        "best_val_metrics": best_val,
        "model_path": str(dirs["models"] / "baseline_lr.joblib"),
        "tfidf_vectorizer_path": str(processed / "tfidf_vectorizer.joblib"),
        "note": "测试集未参与训练与调参，仅用于 evaluate.py 最终评估",
    }
    save_json(dirs["models"] / "baseline_meta.json", meta)
    save_json(
        dirs["logs"] / "baseline_train_summary.json",
        {**meta, "tuning_records": rows, "log_csv": str(log_csv)},
    )

    record = {
        "stage": "train",
        "model": "baseline",
        "seed": seed,
        "config_path": cfg["_config_path"],
        "best_val_metrics": best_val,
        "best_C": best["C"],
        "test_used": False,
        "duration_sec": round(time.time() - start_time, 2),
        "system": get_system_info(),
    }
    append_jsonl(dirs["logs"] / "experiment_log.jsonl", record)
    print(f"[基线] 最优 C={best['C']}，模型已保存: {dirs['models'] / 'baseline_lr.joblib'}")
    return record


def _plot_training_curves(history: list[dict], model_name: str, fig_path: Path) -> None:
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # 保留默认配色，并用不同线型和标记区分曲线，保证黑白打印可辨认
    style_primary = {
        "linestyle": "-", "marker": "o", "markersize": 6,
        "markerfacecolor": "white", "markeredgewidth": 1.3, "linewidth": 2.0,
    }
    style_secondary = {
        "linestyle": "--", "marker": "s", "markersize": 6,
        "markerfacecolor": "white", "markeredgewidth": 1.3, "linewidth": 2.0,
    }
    style_tertiary = {
        "linestyle": "-.", "marker": "^", "markersize": 6,
        "markerfacecolor": "white", "markeredgewidth": 1.3, "linewidth": 2.0,
    }

    axes[0].plot(df["epoch"], df["train_loss"], label="train loss", **style_primary)
    axes[0].plot(df["epoch"], df["val_loss"], label="val loss", **style_secondary)
    axes[0].set_title(f"{model_name.upper()} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["epoch"], df["train_acc"], label="train acc", **style_primary)
    axes[1].plot(df["epoch"], df["val_acc"], label="val acc", **style_secondary)
    axes[1].plot(df["epoch"], df["val_macro_f1"], label="val macro-F1", **style_tertiary)
    axes[1].set_title(f"{model_name.upper()} - Accuracy / Macro-F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def _validate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    """在验证集上计算损失、Accuracy、Macro-F1、AUC。"""
    model.eval()
    total_loss = 0.0
    total = 0
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        total_loss += loss.item() * len(yb)
        total += len(yb)
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_labels.append(yb.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    metrics = compute_metrics(y_true, y_prob)
    metrics["loss"] = float(total_loss / max(total, 1))
    return metrics


def train_deep(
    model_name: str,
    cfg: dict,
    dirs: dict,
    seed: int,
    device: torch.device,
    epochs_override: int | None = None,
    embedding_matrix: np.ndarray | None = None,
    freeze_embeddings: bool = False,
    run_name: str | None = None,
    embedding_tag: str | None = None,
    embedding_file: str | None = None,
) -> dict:
    """训练深度模型。

    默认行为与原实验一致；传入 embedding_matrix / run_name 等参数时，
    可训练 Word2Vec/GloVe 表征消融变体，且输出文件使用 run_name 前缀，
    不会覆盖原有的 TextCNN/BiLSTM/GRU 结果。
    """
    run_name = run_name or model_name
    print("\n" + "=" * 70)
    print(f"训练深度模型：{run_name}（结构={model_name}）")
    print("=" * 70)
    start_time = time.time()
    set_seed(seed)  # 每个模型训练前重新固定随机种子

    processed = dirs["data_processed"]
    data = np.load(processed / "dl_data.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    with open(processed / "vocab.json", "r", encoding="utf-8") as f:
        vocab = json.load(f)
    vocab_size = len(vocab)
    max_len = int(X_train.shape[1])

    tcfg = cfg["training"]
    batch_size = int(tcfg["batch_size"])
    epochs = int(epochs_override if epochs_override is not None else tcfg["epochs"])
    lr = float(tcfg["learning_rate"])
    weight_decay = float(tcfg["weight_decay"])
    patience = int(tcfg["early_stopping_patience"])
    grad_clip = float(tcfg.get("grad_clip", 0.0))

    train_ds = TensorDataset(torch.from_numpy(X_train).long(), torch.from_numpy(y_train).long())
    val_ds = TensorDataset(torch.from_numpy(X_val).long(), torch.from_numpy(y_val).long())
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model(
        model_name,
        vocab_size,
        cfg,
        embedding_matrix=embedding_matrix,
        freeze_embeddings=freeze_embeddings,
    ).to(device)
    n_params_total = sum(p.numel() for p in model.parameters())
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    actual_embed_dim = int(model.embedding.embedding_dim) if hasattr(model, "embedding") else None
    print(
        f"[环境] device={device}  vocab_size={vocab_size}  max_len={max_len}  "
        f"embed_dim={actual_embed_dim}  总参数={n_params_total:,}  "
        f"可训练参数={n_params:,}  batch_size={batch_size}  epochs={epochs}"
    )

    opt_name = str(tcfg.get("optimizer", "adamw")).lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    scheduler = None
    if str(tcfg.get("scheduler", "reduce_on_plateau")).lower() == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(tcfg.get("scheduler_factor", 0.5)),
            patience=int(tcfg.get("scheduler_patience", 1)),
        )
    criterion = nn.CrossEntropyLoss()

    log_csv = dirs["logs"] / f"{run_name}_train_log.csv"
    best_ckpt = dirs["models"] / f"{run_name}_best.pt"
    meta_path = dirs["models"] / f"{run_name}_meta.json"
    curve_path = dirs["figures"] / f"{run_name}_training_curve.png"

    history: list[dict] = []
    best_val_loss = float("inf")
    best_row: dict | None = None
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        bar = tqdm(train_loader, desc=f"{run_name} epoch {epoch}/{epochs}", leave=False)
        for xb, yb in bar:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += len(yb)
            bar.set_postfix(loss=f"{total_loss / max(total, 1):.4f}")

        train_loss = total_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_metrics = _validate(model, val_loader, criterion, device)
        current_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step(val_metrics["loss"])

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_acc": round(val_metrics["accuracy"], 5),
            "val_macro_f1": round(val_metrics["macro_f1"], 5),
            "val_roc_auc": round(val_metrics["roc_auc"], 5),
            "elapsed_sec": round(time.time() - epoch_start, 2),
        }
        history.append(row)
        print(
            f"[{run_name}] epoch {epoch}/{epochs} lr={current_lr:.2e} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} val_auc={val_metrics['roc_auc']:.4f} "
            f"({row['elapsed_sec']}s)"
        )

        # 保存验证集损失最低的模型（早停依据）
        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_row = dict(row)
            patience_counter = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[{run_name}] 验证集损失连续 {patience} 轮未下降，触发早停（第 {epoch} 轮）")
                break

    # 保存训练日志、训练曲线与元信息
    pd.DataFrame(history).to_csv(log_csv, index=False, encoding="utf-8")
    _plot_training_curves(history, run_name, curve_path)

    total_duration = round(time.time() - start_time, 2)
    meta = {
        "model": model_name,
        "run_name": run_name,
        "vocab_size": vocab_size,
        "max_len": max_len,
        "embed_dim": actual_embed_dim,
        "num_parameters": int(n_params_total),
        "num_trainable_parameters": int(n_params),
        "embedding_tag": embedding_tag,
        "embedding_file": embedding_file,
        "freeze_embeddings": bool(freeze_embeddings),
        "model_config": cfg["models"][model_name],
        "training_config": {
            "batch_size": batch_size,
            "epochs": epochs,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "optimizer": opt_name,
            "scheduler": tcfg.get("scheduler"),
            "scheduler_factor": tcfg.get("scheduler_factor"),
            "scheduler_patience": tcfg.get("scheduler_patience"),
            "early_stopping_patience": patience,
            "grad_clip": grad_clip,
        },
        "seed": seed,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_row["val_acc"]) if best_row else None,
        "best_val_macro_f1": float(best_row["val_macro_f1"]) if best_row else None,
        "best_val_roc_auc": float(best_row["val_roc_auc"]) if best_row else None,
        "epochs_run": len(history),
        "duration_sec": total_duration,
        "checkpoint_path": str(best_ckpt),
        "note": "测试集未参与训练与调参，仅用于最终评估",
    }
    save_json(meta_path, meta)

    record = {
        "stage": "train",
        "model": model_name,
        "run_name": run_name,
        "embedding_tag": embedding_tag,
        "freeze_embeddings": bool(freeze_embeddings),
        "seed": seed,
        "config_path": cfg["_config_path"],
        "best_epoch": best_epoch,
        "best_val_metrics": {
            "accuracy": meta["best_val_acc"],
            "macro_f1": meta["best_val_macro_f1"],
            "roc_auc": meta["best_val_roc_auc"],
            "loss": meta["best_val_loss"],
        },
        "test_used": False,
        "duration_sec": total_duration,
        "system": get_system_info(),
    }
    append_jsonl(dirs["logs"] / "experiment_log.jsonl", record)
    print(
        f"[{run_name}] 训练完成，最优 epoch={best_epoch}，最佳验证损失={best_val_loss:.4f}，"
        f"模型已保存: {best_ckpt}"
    )
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="训练文本分类模型")
    parser.add_argument(
        "--model",
        choices=["baseline", "textcnn", "bilstm", "gru", "all"],
        default="all",
        help="要训练的模型（all 依次训练全部）",
    )
    parser.add_argument("--config", default="configs/config.yaml", help="配置文件路径")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置中的训练轮数（调试用）")
    parser.add_argument("--device", default=None, help="覆盖配置中的设备（auto/cpu/cuda）")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["seed"])
    dirs = get_dirs(cfg)
    device_str = args.device if args.device else cfg["training"].get("device", "auto")
    device = get_device(device_str)

    models = ["baseline", "textcnn", "bilstm", "gru"] if args.model == "all" else [args.model]
    print(f"[开始] 训练模型: {models}  seed={seed}  device={device}")
    print(f"[配置] {cfg['_config_path']}")

    for name in models:
        if name == "baseline":
            train_baseline(cfg, dirs, seed)
        else:
            train_deep(name, cfg, dirs, seed, device, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
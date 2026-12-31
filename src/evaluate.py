"""模型最终评估脚本（测试集仅在此处使用一次）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import build_model
from src.utils import get_device, get_dirs, load_config, save_json

ALL_MODELS = ["baseline", "textcnn", "bilstm", "gru"]


def predict_baseline(cfg: dict, dirs: dict) -> np.ndarray:
    """返回测试集正类概率。"""
    processed = dirs["data_processed"]
    model_path = dirs["models"] / "baseline_lr.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"未找到基线模型: {model_path}，请先运行 src.train --model baseline")
    model = joblib.load(model_path)
    X_test = sp.load_npz(processed / "tfidf_test.npz")
    return model.predict_proba(X_test)[:, 1]


@torch.no_grad()
def predict_deep(model_name: str, cfg: dict, dirs: dict, device: torch.device, batch_size: int = 128) -> np.ndarray:
    """返回测试集正类概率。"""
    processed = dirs["data_processed"]
    ckpt_path = dirs["models"] / f"{model_name}_best.pt"
    meta_path = dirs["models"] / f"{model_name}_meta.json"
    if not ckpt_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"未找到模型文件 {ckpt_path}，请先运行 src.train --model {model_name}"
        )

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    model = build_model(model_name, int(meta["vocab_size"]), cfg)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    test_data = np.load(processed / "dl_data.npz")["X_test"]
    loader = DataLoader(
        TensorDataset(torch.from_numpy(test_data).long()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    probs = []
    for (xb,) in loader:
        logits = model(xb.to(device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def plot_confusion_matrix(cm: np.ndarray, model_name: str, fig_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["Negative (0)", "Positive (1)"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    # 用黑色网格线分隔单元格，避免黑白打印时相邻色块边界不清。
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_axisbelow(False)
    ax.grid(which="minor", color="black", linestyle="-", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{model_name.upper()} - Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def plot_roc(y_true: np.ndarray, y_prob: np.ndarray, model_name: str, auc: float, fig_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot(fpr, tpr, linewidth=2.2, linestyle="-", label=f"{model_name} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{model_name.upper()} - ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="在测试集上评估文本分类模型")
    parser.add_argument("--model", choices=ALL_MODELS + ["all"], default="all")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dirs = get_dirs(cfg)
    device = get_device(args.device if args.device else cfg["training"].get("device", "auto"))
    models = ALL_MODELS if args.model == "all" else [args.model]

    processed = dirs["data_processed"]
    test_df = pd.read_csv(processed / "test.csv")
    y_test = np.load(processed / "dl_data.npz")["y_test"]
    test_texts = test_df["text"].fillna("").astype(str).tolist()
    if len(test_texts) != len(y_test):
        raise RuntimeError("test.csv 与 dl_data.npz 中测试集样本数不一致，请重新运行 preprocess")

    evaluated: list[str] = []
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name in models:
        try:
            if name == "baseline":
                y_prob = predict_baseline(cfg, dirs)
            else:
                y_prob = predict_deep(name, cfg, dirs, device)
        except FileNotFoundError as exc:
            print(f"[跳过] {exc}")
            continue

        y_pred = (y_prob >= 0.5).astype(int)
        acc = float(accuracy_score(y_test, y_pred))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))
        auc = float(roc_auc_score(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(
            y_test, y_pred, target_names=["negative", "positive"], digits=4, output_dict=True
        )

        metrics = {
            "model": name,
            "split": "test",
            "n_samples": int(len(y_test)),
            "threshold": 0.5,
            "accuracy": round(acc, 5),
            "macro_f1": round(macro_f1, 5),
            "weighted_f1": round(weighted_f1, 5),
            "roc_auc": round(auc, 5),
            "confusion_matrix": cm.tolist(),
            "confusion_matrix_order": ["negative", "positive"],
            "classification_report": report,
        }
        save_json(dirs["metrics"] / f"{name}_metrics.json", metrics)

        plot_confusion_matrix(cm, name, dirs["figures"] / f"{name}_confusion_matrix.png")
        plot_roc(y_test, y_prob, name, auc, dirs["figures"] / f"{name}_roc_curve.png")
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves[name] = (fpr, tpr, auc)

        # 误分类样本（按错误置信度降序，便于误差分析）
        wrong_mask = y_pred != y_test
        wrong_conf = np.where(y_pred[wrong_mask] == 1, y_prob[wrong_mask], 1 - y_prob[wrong_mask])
        wrong_idx = np.where(wrong_mask)[0]
        order = np.argsort(-wrong_conf)
        mis = pd.DataFrame(
            {
                "text": [test_texts[i] for i in wrong_idx[order]],
                "true_label": y_test[wrong_idx[order]],
                "pred_label": y_pred[wrong_idx[order]],
                "prob_positive": np.round(y_prob[wrong_idx[order]], 4),
            }
        )
        mis_csv = dirs["logs"] / f"{name}_misclassified.csv"
        mis.to_csv(mis_csv, index=False, encoding="utf-8-sig")

        evaluated.append(name)
        print(
            f"[评估] {name:<8} acc={acc:.4f} macro_f1={macro_f1:.4f} "
            f"weighted_f1={weighted_f1:.4f} auc={auc:.4f} 误分类={int(wrong_mask.sum())}/{len(y_test)}"
        )
        print(f"       混淆矩阵 [[TN FP],[FN TP]] = {cm.tolist()}")
        print(f"       误分类样本已保存: {mis_csv}")

    if len(roc_curves) >= 2:
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        # 保留默认配色，并用不同线型和标记区分模型曲线，便于黑白打印
        roc_styles = [
            {"linestyle": "-", "marker": "o"},
            {"linestyle": "--", "marker": "s"},
            {"linestyle": "-.", "marker": "^"},
            {"linestyle": ":", "marker": "D"},
        ]
        for i, (name, (fpr, tpr, auc)) in enumerate(roc_curves.items()):
            style = roc_styles[i % len(roc_styles)]
            line, = ax.plot(
                fpr, tpr, linewidth=2.2,
                linestyle=style["linestyle"],
                marker=style["marker"],
                markersize=5.5,
                markevery=max(1, len(fpr) // 8),
                label=f"{name} (AUC = {auc:.4f})",
            )
            line.set_markerfacecolor("white")
            line.set_markeredgecolor(line.get_color())
            line.set_markeredgewidth(1.3)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve Comparison (Test Set)")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(dirs["figures"] / "roc_comparison.png", dpi=150)
        plt.close(fig)

    # 汇总所有已评估模型的性能对比表
    rows = []
    for name in ALL_MODELS:
        p = dirs["metrics"] / f"{name}_metrics.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                m = json.load(f)
            rows.append(
                {
                    "model": m["model"],
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "weighted_f1": m["weighted_f1"],
                    "roc_auc": m["roc_auc"],
                    "n_test": m["n_samples"],
                    "test_set": "IMDB official test (25,000)",
                }
            )
    if rows:
        comp_df = pd.DataFrame(rows)
        comp_csv = dirs["metrics"] / "model_comparison.csv"
        comp_df.to_csv(comp_csv, index=False, encoding="utf-8")
        print("\n================ 模型性能对比（测试集） ================")
        print(comp_df.to_string(index=False))
        print(f"对比表已保存: {comp_csv}")


if __name__ == "__main__":
    main()
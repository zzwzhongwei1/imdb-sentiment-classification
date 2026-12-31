"""自训练 Word2Vec / GloVe 词向量与表征消融实验。"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

from src.embeddings import (
    load_embedding_artifact,
    load_glove_embedding,
    train_word2vec_embedding,
)
from src.evaluate import plot_confusion_matrix, plot_roc
from src.models import build_model
from src.train import train_deep
from src.utils import (
    get_device,
    get_dirs,
    load_config,
    save_json,
    set_seed,
)


def _variant_name(model_name: str, embedding_tag: str, mode: str) -> str:
    return f"{model_name}_{embedding_tag}_{mode}"


def _embedding_meta_path(dirs: dict, tag: str) -> Path:
    return dirs["embeddings"] / f"{tag}_meta.json"


def _embedding_matrix_path(dirs: dict, tag: str) -> Path:
    return dirs["embeddings"] / f"{tag}_embedding.npy"


def prepare_embedding(args, cfg: dict, dirs: dict) -> dict:
    """训练/构建词向量矩阵。"""
    tag = args.tag or args.method
    if args.method == "word2vec":
        w2v_cfg = cfg.get("embedding_ablation", {}).get("word2vec", {})
        meta = train_word2vec_embedding(
            processed_dir=dirs["data_processed"],
            embedding_dir=dirs["embeddings"],
            tag=tag,
            vector_size=int(args.vector_size if args.vector_size is not None else w2v_cfg.get("vector_size", 128)),
            window=int(args.window if args.window is not None else w2v_cfg.get("window", 5)),
            min_count=int(args.min_count if args.min_count is not None else w2v_cfg.get("min_count", 2)),
            sg=int(args.sg if args.sg is not None else w2v_cfg.get("sg", 1)),
            negative=int(args.negative if args.negative is not None else w2v_cfg.get("negative", 5)),
            epochs=int(args.epochs if args.epochs is not None else w2v_cfg.get("epochs", 10)),
            workers=int(args.workers if args.workers is not None else w2v_cfg.get("workers", 1)),
            seed=int(cfg["seed"]),
        )
    elif args.method == "glove":
        if not args.glove_path:
            raise ValueError(
                "使用 --method glove 时必须提供 --glove-path，例如：\n"
                "python -m src.embedding_ablation prepare --method glove "
                "--glove-path D:\\path\\glove.6B.100d.txt --tag glove"
            )
        meta = load_glove_embedding(
            glove_path=Path(args.glove_path),
            processed_dir=dirs["data_processed"],
            embedding_dir=dirs["embeddings"],
            tag=tag,
            seed=int(cfg["seed"]),
        )
    else:
        raise ValueError(f"未知 --method: {args.method}")

    print(f"[词向量] 已准备: tag={meta['tag']}  method={meta['method']}  "
          f"dim={meta['vector_size']}  覆盖率={meta['coverage']:.2%}")
    print(f"[词向量] 矩阵: {meta['matrix_path']}")
    return meta


def _ensure_embedding(tag: str, cfg: dict, dirs: dict, allow_auto_prepare: bool = True):
    """确保 embedding 产物存在；如果不存在且 tag=word2vec，可自动准备。"""
    np_path = _embedding_matrix_path(dirs, tag)
    meta_path = _embedding_meta_path(dirs, tag)
    if np_path.exists() and meta_path.exists():
        return load_embedding_artifact(dirs["embeddings"], tag)

    if allow_auto_prepare and tag == "word2vec":
        print("[词向量] 未发现 Word2Vec 产物，自动执行 prepare ...")
        w2v_cfg = cfg.get("embedding_ablation", {}).get("word2vec", {})
        meta = train_word2vec_embedding(
            processed_dir=dirs["data_processed"],
            embedding_dir=dirs["embeddings"],
            tag=tag,
            vector_size=int(w2v_cfg.get("vector_size", 128)),
            window=int(w2v_cfg.get("window", 5)),
            min_count=int(w2v_cfg.get("min_count", 2)),
            sg=int(w2v_cfg.get("sg", 1)),
            negative=int(w2v_cfg.get("negative", 5)),
            epochs=int(w2v_cfg.get("epochs", 10)),
            workers=int(w2v_cfg.get("workers", 1)),
            seed=int(cfg["seed"]),
        )
        return load_embedding_artifact(dirs["embeddings"], tag)

    raise FileNotFoundError(
        f"未找到 embedding 产物: {np_path}\n"
        f"请先运行 prepare，例如：\n"
        f"python -m src.embedding_ablation prepare --method {tag} --tag {tag}"
    )


def train_variants(args, cfg: dict, dirs: dict) -> None:
    """训练 frozen / finetuned（或指定 mode）消融变体。"""
    model_name = args.model
    tag = args.embedding or "word2vec"
    modes = ["frozen", "finetuned"] if args.mode == "both" else [args.mode]

    matrix, emb_meta, matrix_path, _ = _ensure_embedding(
        tag=tag, cfg=cfg, dirs=dirs, allow_auto_prepare=True
    )
    print(f"[消融训练] 模型={model_name}  词向量={tag}  dim={matrix.shape[1]}  "
          f"模式={modes}  seed={cfg['seed']}")
    device = get_device(args.device if args.device else cfg["training"].get("device", "auto"))

    for mode in modes:
        run_name = _variant_name(model_name, tag, mode)
        freeze = (mode == "frozen")
        print("\n" + "=" * 70)
        print(f"[消融训练] {run_name}  (freeze_embeddings={freeze})")
        print("=" * 70)
        train_deep(
            model_name=model_name,
            cfg=cfg,
            dirs=dirs,
            seed=int(cfg["seed"]),
            device=device,
            epochs_override=args.epochs,
            embedding_matrix=matrix,
            freeze_embeddings=freeze,
            run_name=run_name,
            embedding_tag=tag,
            embedding_file=str(matrix_path),
        )


@torch.no_grad()
def _predict_variant(model_name: str, meta: dict, cfg: dict, dirs: dict, device: torch.device):
    processed = dirs["data_processed"]
    data = np.load(processed / "dl_data.npz")
    X_test = data["X_test"]
    y_test = data["y_test"]

    model = build_model(
        model_name,
        int(meta["vocab_size"]),
        cfg,
        embed_dim_override=meta.get("embed_dim"),
    )
    state = torch.load(meta["checkpoint_path"], map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test).long()),
        batch_size=128,
        shuffle=False,
        num_workers=0,
    )
    probs = []
    for (xb,) in loader:
        logits = model(xb.to(device))
        probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    y_prob = np.concatenate(probs)
    return y_test, y_prob


def evaluate_variants(args, cfg: dict, dirs: dict) -> None:
    """在测试集上评估消融变体，并生成对比表。"""
    model_name = args.model
    tag = args.embedding or "word2vec"
    modes = ["frozen", "finetuned"]
    device = get_device(args.device if args.device else cfg["training"].get("device", "auto"))

    processed = dirs["data_processed"]
    test_csv = processed / "test.csv"
    test_texts = None
    if test_csv.exists():
        test_texts = pd.read_csv(test_csv, usecols=["text"])["text"].fillna("").astype(str).tolist()
    else:
        print("[评估][警告] 未找到 test.csv，误分类文件将不包含原文文本")

    rows = []
    # 原有随机初始化模型（例如 textcnn_metrics.json）
    random_metrics_path = dirs["metrics"] / f"{model_name}_metrics.json"
    if random_metrics_path.exists():
        with open(random_metrics_path, "r", encoding="utf-8") as f:
            rm = json.load(f)
        rows.append({
            "variant": f"{model_name}_random",
            "representation": "random",
            "mode": "from_scratch",
            "accuracy": rm["accuracy"],
            "macro_f1": rm["macro_f1"],
            "weighted_f1": rm["weighted_f1"],
            "roc_auc": rm["roc_auc"],
            "n_test": rm["n_samples"],
            "embed_dim": cfg["models"][model_name].get("embed_dim", 128),
            "freeze_embeddings": False,
            "best_epoch": None,
            "embedding_tag": None,
        })
        print(f"[评估] 纳入原有随机初始化结果: {random_metrics_path.name} "
              f"acc={rm['accuracy']:.4f} macro_f1={rm['macro_f1']:.4f} auc={rm['roc_auc']:.4f}")

    for mode in modes:
        run_name = _variant_name(model_name, tag, mode)
        ckpt_path = dirs["models"] / f"{run_name}_best.pt"
        meta_path = dirs["models"] / f"{run_name}_meta.json"
        if not ckpt_path.exists() or not meta_path.exists():
            print(f"[跳过] 未找到 {run_name} 的模型/元数据，请先训练: "
                  f"python -m src.embedding_ablation train --model {model_name} "
                  f"--embedding {tag} --mode {mode}")
            continue
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        y_test, y_prob = _predict_variant(model_name, meta, cfg, dirs, device)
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
            "model": run_name,
            "architecture": model_name,
            "representation": tag,
            "mode": mode,
            "freeze_embeddings": bool(meta.get("freeze_embeddings", mode == "frozen")),
            "embed_dim": meta.get("embed_dim"),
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
        save_json(dirs["metrics"] / f"{run_name}_metrics.json", metrics)

        plot_confusion_matrix(cm, run_name, dirs["figures"] / f"{run_name}_confusion_matrix.png")
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plot_roc(y_test, y_prob, run_name, auc, dirs["figures"] / f"{run_name}_roc_curve.png")

        # 误分类样本（保持与 evaluate.py 相同的列和排序逻辑）
        if test_texts is not None and len(test_texts) == len(y_test):
            wrong_mask = y_pred != y_test
            wrong_conf = np.where(y_pred[wrong_mask] == 1, y_prob[wrong_mask], 1 - y_prob[wrong_mask])
            wrong_idx = np.where(wrong_mask)[0]
            order = np.argsort(-wrong_conf)
            mis = pd.DataFrame({
                "text": [test_texts[i] for i in wrong_idx[order]],
                "true_label": y_test[wrong_idx[order]],
                "pred_label": y_pred[wrong_idx[order]],
                "prob_positive": np.round(y_prob[wrong_idx[order]], 4),
            })
            mis.to_csv(dirs["logs"] / f"{run_name}_misclassified.csv", index=False, encoding="utf-8-sig")

        rows.append({
            "variant": run_name,
            "representation": tag,
            "mode": mode,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "roc_auc": metrics["roc_auc"],
            "n_test": metrics["n_samples"],
            "embed_dim": metrics["embed_dim"],
            "freeze_embeddings": metrics["freeze_embeddings"],
            "best_epoch": meta.get("best_epoch"),
            "embedding_tag": tag,
        })
        print(
            f"[评估] {run_name:<28} acc={acc:.4f} macro_f1={macro_f1:.4f} "
            f"weighted_f1={weighted_f1:.4f} auc={auc:.4f} 误分类={int((y_pred != y_test).sum())}/{len(y_test)}"
        )
        print(f"       混淆矩阵 [[TN FP],[FN TP]] = {cm.tolist()}")

    if rows:
        comp = pd.DataFrame(rows)
        comp_path = dirs["metrics"] / f"embedding_ablation_{model_name}_{tag}.csv"
        comp.to_csv(comp_path, index=False, encoding="utf-8")
        print("\n================ 表征消融对比（测试集） ================")
        print(comp.to_string(index=False))
        print(f"对比表已保存: {comp_path}")
    else:
        print("[评估] 没有可汇总的结果（可能尚未训练模型，或 model/embedding 参数不匹配）")


def run_all(args, cfg: dict, dirs: dict) -> None:
    """准备词向量 -> 训练两种模式 -> 评估，一条命令完成。"""
    tag = args.embedding or "word2vec"
    if not (_embedding_matrix_path(dirs, tag).exists() and _embedding_meta_path(dirs, tag).exists()):
        if tag == "word2vec":
            print("[run] 未发现 Word2Vec 产物，自动准备 ...")
            w2v_cfg = cfg.get("embedding_ablation", {}).get("word2vec", {})
            train_word2vec_embedding(
                processed_dir=dirs["data_processed"],
                embedding_dir=dirs["embeddings"],
                tag=tag,
                vector_size=int(w2v_cfg.get("vector_size", 128)),
                window=int(w2v_cfg.get("window", 5)),
                min_count=int(w2v_cfg.get("min_count", 2)),
                sg=int(w2v_cfg.get("sg", 1)),
                negative=int(w2v_cfg.get("negative", 5)),
                epochs=int(w2v_cfg.get("epochs", 10)),
                workers=int(w2v_cfg.get("workers", 1)),
                seed=int(cfg["seed"]),
            )
        else:
            raise FileNotFoundError(
                f"未找到 embedding 产物: {_embedding_matrix_path(dirs, tag)}。\n"
                f"请先运行 prepare，例如：\n"
                f"python -m src.embedding_ablation prepare --method glove --glove-path <GloVe文件> --tag {tag}"
            )

    t0 = time.time()
    train_variants(args, cfg, dirs)
    evaluate_variants(args, cfg, dirs)
    print(f"\n[完成] 表征消融全部流程耗时 {time.time() - t0:.1f}s")


def _add_common_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", choices=["textcnn", "bilstm", "gru"], default="textcnn",
                   help="深度模型结构（默认 textcnn；初版消融只跑一个模型即可）")
    p.add_argument("--embedding", default="word2vec", help="词向量 tag（默认 word2vec；GloVe 用 glove）")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--device", default=None, help="cpu/cuda；默认读取配置 auto")
    p.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数（调试用）")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="自训练 Word2Vec/GloVe 词向量与表征消融实验",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="训练 Word2Vec 或读取 GloVe 文件，构建 embedding 矩阵")
    p_prep.add_argument("--method", choices=["word2vec", "glove"], default="word2vec")
    p_prep.add_argument("--tag", default=None, help="产物 tag；默认与 method 相同")
    p_prep.add_argument("--glove-path", default=None, help="GloVe 文本文件路径（method=glove 时必填）")
    p_prep.add_argument("--vector-size", type=int, default=None)
    p_prep.add_argument("--window", type=int, default=None)
    p_prep.add_argument("--min-count", type=int, default=None)
    p_prep.add_argument("--sg", type=int, choices=[0, 1], default=None)
    p_prep.add_argument("--negative", type=int, default=None)
    p_prep.add_argument("--epochs", type=int, default=None)
    p_prep.add_argument("--workers", type=int, default=None)
    p_prep.add_argument("--config", default="configs/config.yaml")

    p_train = sub.add_parser("train", help="训练 frozen/finetuned 消融模型")
    _add_common_run_args(p_train)
    p_train.add_argument("--mode", choices=["frozen", "finetuned", "both"], default="both")

    p_eval = sub.add_parser("evaluate", help="在测试集评估消融模型并汇总对比表")
    _add_common_run_args(p_eval)

    p_run = sub.add_parser("run", help="自动准备 Word2Vec -> 训练 frozen/finetuned -> 评估")
    _add_common_run_args(p_run)
    p_run.add_argument("--mode", choices=["frozen", "finetuned", "both"], default="both")

    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    if len(sys.argv) == 1:
        print("[默认] 未提供命令行参数，自动执行: run --model textcnn --embedding word2vec")
        sys.argv = [sys.argv[0], "run", "--model", "textcnn", "--embedding", "word2vec"]
    parser = build_parser()
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    dirs = get_dirs(cfg)

    if args.command == "prepare":
        prepare_embedding(args, cfg, dirs)
    elif args.command == "train":
        train_variants(args, cfg, dirs)
    elif args.command == "evaluate":
        evaluate_variants(args, cfg, dirs)
    elif args.command == "run":
        run_all(args, cfg, dirs)
    else:
        parser.error(f"未知命令: {args.command}")


if __name__ == "__main__":
    main()
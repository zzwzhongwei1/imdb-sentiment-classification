"""通用工具：配置加载、随机种子、设备选择、实验日志与系统信息。"""
from __future__ import annotations

import json
import os
import platform
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

# 项目根目录（src 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    """加载 YAML 配置。相对路径优先相对于项目根目录解析。"""
    path = Path(config_path)
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        path = candidate if candidate.exists() else Path.cwd() / path
    if not path.exists():
        raise FileNotFoundError(f"找不到配置文件: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_path(path: str | Path) -> Path:
    """把相对路径解析为项目根目录下的绝对路径。"""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_dirs(cfg: dict) -> dict[str, Path]:
    """创建并返回常用输出目录的绝对路径字典。"""
    dirs = {
        "data_raw": resolve_path(cfg["data"]["raw_dir"]),
        "data_processed": resolve_path(cfg["data"]["processed_dir"]),
        "logs": resolve_path(cfg["paths"]["logs_dir"]),
        "models": resolve_path(cfg["paths"]["models_dir"]),
        "metrics": resolve_path(cfg["paths"]["metrics_dir"]),
        "figures": resolve_path(cfg["paths"]["figures_dir"]),
        "embeddings": resolve_path(cfg["paths"].get("embeddings_dir", "data/processed/embeddings")),
    }
    for d in dirs.values():
        ensure_dir(d)
    return dirs


def set_seed(seed: int) -> None:
    """固定随机种子，保证数据划分、参数初始化与训练过程可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def get_system_info() -> dict:
    """记录实验环境信息（Python / 框架版本 / CPU / GPU）。"""
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda_version"] = torch.version.cuda
    return info


def append_jsonl(path: str | Path, record: dict) -> None:
    """向 JSON Lines 实验日志追加一条记录。"""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def save_json(path: str | Path, obj: dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
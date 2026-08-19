"""Helpers for ml_starter_notebook: local datasets + quick smoke runs."""

from __future__ import annotations

import json
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

QUICK_N = 4

DATA_ROOT = Path(__file__).resolve().parent / "data"
MODELS_DIR = DATA_ROOT / "models"
DATASETS = {
    "cmapss": DATA_ROOT / "dataset_cmapss",
    "ai4i": DATA_ROOT / "dataset_ai4i",
    "maint_logs": DATA_ROOT / "dataset_maint_logs",
    "neu_cls": DATA_ROOT / "dataset_neu_cls",
    "neu_det": DATA_ROOT / "dataset_neu_det",
}

CMAPSS_URL = "https://raw.githubusercontent.com/ericlrf/rul/main/CMAPSSData/train_FD001.txt"
AI4I_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"

CMAPSS_COLS = (
    ["unit", "cycle"]
    + [f"op_set_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def rmse(y_true, y_pred) -> float:
    """RMSE compatible with older scikit-learn (no squared=False)."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def save_joblib(obj, name: str) -> Path:
    """Save a sklearn model / pipeline / metadata bundle next to the notebook."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(obj, path)
    print(f"joblib saved -> {path} ({path.stat().st_size} bytes)")
    return path


def load_joblib(name: str):
    path = MODELS_DIR / f"{name}.joblib"
    obj = joblib.load(path)
    print(f"joblib loaded <- {path}")
    return obj


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading -> {dest}")
        urllib.request.urlretrieve(url, dest)
    else:
        print(f"Using cached -> {dest}")
    return dest


def load_cmapss() -> pd.DataFrame:
    path = download_file(CMAPSS_URL, DATASETS["cmapss"] / "train_FD001.txt")
    return pd.read_csv(path, sep=r"\s+", header=None, names=CMAPSS_COLS)


def load_ai4i() -> pd.DataFrame:
    path = download_file(AI4I_URL, DATASETS["ai4i"] / "ai4i2020.csv")
    return pd.read_csv(path)


def subset_cmapss(df: pd.DataFrame, n_units: int = QUICK_N) -> pd.DataFrame:
    units = sorted(df["unit"].unique())[:n_units]
    return df[df["unit"].isin(units)].copy()


def subset_ai4i(df: pd.DataFrame, n_rows: int = QUICK_N) -> pd.DataFrame:
    failures = df[df["Machine failure"] == 1]
    ok = df[df["Machine failure"] == 0]
    n_fail = min(max(1, n_rows // 2), len(failures))
    n_ok = min(n_rows - n_fail, len(ok))
    return pd.concat([failures.head(n_fail), ok.head(n_ok)], ignore_index=True)


MAINT_LOGS = [
    ("аварийная остановка линии из-за перегрева подшипника валка №3", "critical"),
    ("EMERGENCY: spindle motor tripped, production halted", "critical"),
    ("утечка гидравлики на прессе P-12, масло на полу", "critical"),
    ("датчик вибрации превысил порог 8.5 мм/с на насосе N-7", "urgent"),
    ("повышенный шум редуктора конвейера C-2, требуется осмотр", "urgent"),
    ("tool wear reached 198 min, replace cutter before next batch", "urgent"),
    ("плановая замена фильтра на компрессоре по графику ТО", "planned"),
    ("scheduled lubrication of bearing housing unit 4", "planned"),
    ("калибровка датчика температуры печи по регламенту", "planned"),
    ("смена завершена без замечаний", "info"),
    ("оператор сменил режим резания с 1200 на 1150 rpm", "info"),
    ("shift handover completed, all parameters within spec", "info"),
    ("трещина на защитном кожухе, не влияет на работу", "urgent"),
    ("заклинивание задвижки охлаждения, риск перегрева", "critical"),
    ("профилактический осмотр электрошкафа секции B", "planned"),
    ("замена масла в редукторе по наработке 2000 ч", "planned"),
    ("вибрация в норме, параметры стабильны", "info"),
    ("аномальный рост температуры стана +15K за 10 мин", "critical"),
    ("износ режущего инструмента 85%, замена в конце смены", "urgent"),
    ("проверка натяжения ремня привода выполнена", "planned"),
]


def save_maint_logs() -> Path:
    out_dir = DATASETS["maint_logs"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "maint_logs.csv"
    if not path.exists():
        pd.DataFrame(MAINT_LOGS, columns=["text", "label"]).to_csv(path, index=False)
        print(f"Saved -> {path}")
    else:
        print(f"Using cached -> {path}")
    return path


def load_maint_logs() -> pd.DataFrame:
    return pd.read_csv(save_maint_logs())


def _make_defect_image(kind: str, size: int = 128):
    from PIL import Image, ImageDraw

    img = Image.new("L", (size, size), color=180)
    draw = ImageDraw.Draw(img)
    if kind == "Cr":
        for i in range(0, size, 12):
            draw.line([(i, 0), (i + 20, size)], fill=60, width=1)
    elif kind == "Sc":
        draw.line([(10, 10), (size - 10, size - 10)], fill=30, width=4)
    elif kind == "In":
        draw.ellipse([40, 40, 80, 80], fill=40)
    else:
        draw.rectangle([25, 25, 100, 100], outline=30, width=3)
    return img.convert("RGB")


def ensure_neu_cls_demo(n_images: int = QUICK_N) -> Path:
    root = DATASETS["neu_cls"]
    classes = ["Cr", "In", "Pa", "PS", "RS", "Sc"]
    marker = root / ".ready"
    if marker.exists():
        print(f"Using cached -> {root}")
        return root

    for cls in classes[:n_images]:
        cls_dir = root / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        img = _make_defect_image(cls)
        img.save(cls_dir / f"{cls}_demo.jpg")

    marker.write_text("ok")
    print(f"Created demo NEU-CLS ({n_images} classes) -> {root}")
    return root


def ensure_neu_det_demo(n_images: int = QUICK_N) -> Path:
    root = DATASETS["neu_det"]
    images_dir = root / "IMAGES"
    ann_dir = root / "ANNOTATIONS"
    marker = root / ".ready"
    if marker.exists():
        print(f"Using cached -> {root}")
        return root

    images_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    classes = ["crazing", "inclusion", "patches", "pitted_surface"]

    for i, cls in enumerate(classes[:n_images]):
        kind = ["Cr", "In", "Pa", "PS"][i]
        img = _make_defect_image(kind)
        fname = f"demo_{i + 1}.jpg"
        img.save(images_dir / fname)

        w, h = img.size
        xmin, ymin, xmax, ymax = 20, 20, w - 20, h - 20
        ann = ET.Element("annotation")
        ET.SubElement(ann, "filename").text = fname
        obj = ET.SubElement(ann, "object")
        ET.SubElement(obj, "name").text = cls
        bbox = ET.SubElement(obj, "bndbox")
        for tag, val in [("xmin", xmin), ("ymin", ymin), ("xmax", xmax), ("ymax", ymax)]:
            ET.SubElement(bbox, tag).text = str(val)
        ET.ElementTree(ann).write(ann_dir / f"demo_{i + 1}.xml")

    marker.write_text("ok")
    print(f"Created demo NEU-DET ({n_images} images) -> {root}")
    return root

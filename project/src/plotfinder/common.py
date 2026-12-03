"""Small artifact contracts shared by offline jobs, client and server."""

import hashlib
import json
import os
from pathlib import Path

MODEL_ID = "facebook/dinov2-small"
MODEL_REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
DIM = 384
PREPROCESS = {
    "mode": "RGB",
    "alpha_background": "white",
    "square_padding": "white-centered",
    "size": 224,
    "resample": "bicubic",
    "center_crop": False,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "pooling": "last_hidden_state[:,0]",
    "normalization": "L2",
}
ENCODER_SPEC = {
    "model": MODEL_ID,
    "revision": MODEL_REVISION,
    "dim": DIM,
    "preprocessing": PREPROCESS,
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_catalog(path):
    rows = read_jsonl(path)
    ids = [row["id"] for row in rows]
    if not rows or len(ids) != len(set(ids)) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Catalog must have unique non-negative integer IDs")
    return rows


def image_path(catalog, row):
    root = Path(catalog).resolve().parent
    result = (root / row["image"]).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Catalog image escapes its artifact directory")
    return result

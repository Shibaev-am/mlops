import numpy as np
import pytest
from PIL import Image, ImageDraw

from plotfinder.common import ENCODER_SPEC, atomic_json, sha256, write_jsonl
from plotfinder.data import pixel_hash


@pytest.fixture
def catalog(tmp_path):
    root = tmp_path / "artifacts"
    (root / "images").mkdir(parents=True)
    rows = []
    for i in range(24):
        image = Image.new("RGB", (340 + i * 3, 240 + i * 2), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((30, 20, 320, 220), outline="black", width=2)
        draw.line(
            [(30 + x * 25, 30 + (x * (i + 7) * 13) % 180) for x in range(12)],
            fill=(i * 10, 40, 100),
            width=3,
        )
        image.save(root / "images" / f"{i}.png")
        rows.append(
            {
                "id": i * 17 + 3,
                "figure_id": f"{i}-Figure1.png",
                "paper_id": f"1001.{i:04d}v1",
                "image": f"images/{i}.png",
                "pixel_sha256": pixel_hash(image),
                "title": f"Test paper {i}",
                "caption": f"Figure {i}",
                "compound": False,
                "arxiv_url": f"https://arxiv.org/abs/1001.{i:04d}",
            }
        )
    path = root / "catalog.jsonl"
    write_jsonl(path, rows)
    return path


@pytest.fixture
def index_artifacts(catalog):
    from plotfinder.index import build_index

    values = np.random.default_rng(42).normal(size=(24, 384)).astype(np.float32)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    np.save(catalog.parent / "embeddings.npy", values)
    atomic_json(
        catalog.parent / "embedding-state.json",
        {
            "spec": {
                "catalog_sha256": sha256(catalog),
                "encoder": ENCODER_SPEC,
                "device": "unit-test",
            },
            "next_row": 24,
            "embeddings_sha256": sha256(catalog.parent / "embeddings.npy"),
        },
    )
    build_index(catalog)
    return catalog, values

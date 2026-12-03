"""Freeze ground truth and query bytes before any retrieval experiment."""

import hashlib
import io
import shutil
from pathlib import Path

from PIL import Image

from .common import (
    atomic_json,
    image_path,
    load_catalog,
    read_json,
    read_jsonl,
    sha256,
    write_jsonl,
)
from .data import pixel_hash, rgb

VARIANTS = {"jpeg": [80, 40, 15], "resize": [256, 128, 64], "crop": [90, 75, 50]}


def transform(image, kind, level):
    image = rgb(image)
    if kind == "jpeg":
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=level)
        buffer.seek(0)
        with Image.open(buffer) as result:
            return result.convert("RGB")
    if kind == "resize":
        ratio = level / max(image.size)
        return image.resize(
            (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
            Image.Resampling.BICUBIC,
        )
    if kind == "crop":
        width, height = (
            max(1, round(image.width * level / 100)),
            max(1, round(image.height * level / 100)),
        )
        left, top = (image.width - width) // 2, (image.height - height) // 2
        return image.crop((left, top, left + width, top + height))
    raise ValueError(f"Unknown transformation: {kind}")


def make_queries(catalog, output, test_count=100, dev_count=20, manual_count=20, seed=2026):
    catalog, output = Path(catalog), Path(output)
    if output.exists():
        raise ValueError("Query directory must be new; never overwrite a frozen benchmark")
    if test_count < 1 or dev_count < 0 or manual_count < 0:
        raise ValueError("Invalid query counts")
    rows = load_catalog(catalog)
    # Version variants of one arXiv paper remain in one group.
    candidates = {}
    for row in rows:
        paper = row["paper_id"].split("v")[0]
        candidates.setdefault(paper, []).append(row)
    required = test_count + dev_count + manual_count
    by_paper = {}
    for paper in sorted(
        candidates, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).hexdigest()
    ):
        for row in candidates[paper]:
            with Image.open(image_path(catalog, row)) as image:
                # All resize conditions must really remove information, never upscale.
                if max(image.size) <= 256:
                    continue
                original_hash = pixel_hash(image)
                if any(
                    pixel_hash(transform(image, kind, level)) == original_hash
                    for kind, levels in VARIANTS.items()
                    for level in levels
                ):
                    continue
            by_paper[paper] = row
            break
        if len(by_paper) == required:
            break
    papers = list(by_paper)
    if len(papers) < required:
        raise ValueError(f"Need {required} distinct papers, found {len(papers)}")
    output.mkdir(parents=True)
    (output / "images").mkdir()
    queries, manual = [], []
    for number, paper in enumerate(papers[:required]):
        row = by_paper[paper]
        split = "test" if number < test_count else "dev"
        if number >= test_count + dev_count:
            manual.append(
                {
                    "query_id": f"manual-{row['id']}",
                    "expected_ids": [row["id"]],
                    "paper_id": row["paper_id"],
                    "arxiv_url": row["arxiv_url"],
                    "caption": row["caption"],
                    "figure_id": row["figure_id"],
                    "image": f"images/manual-{row['id']}.png",
                    "split": "manual",
                    "kind": "manual",
                    "level": "screenshot",
                    "reason": "",
                }
            )
            continue
        with Image.open(image_path(catalog, row)) as opened:
            original = rgb(opened)
        for kind, levels in VARIANTS.items():
            for level in levels:
                result = transform(original, kind, level)
                if pixel_hash(original) == pixel_hash(result):
                    raise ValueError(f"Transformation unchanged: ID {row['id']}, {kind}/{level}")
                query_id = f"{split}-{row['id']}-{kind}-{level}"
                relative = f"images/{query_id}.png"
                result.save(output / relative)
                queries.append(
                    {
                        "query_id": query_id,
                        "image": relative,
                        "split": split,
                        "kind": kind,
                        "level": level,
                        "expected_ids": [row["id"]],
                        "paper_id": row["paper_id"],
                        "reason": f"{kind}({level}) applied to catalog ID {row['id']}",
                    }
                )
    write_jsonl(output / "queries.jsonl", queries)
    write_jsonl(output / "manual-template.jsonl", manual)
    atomic_json(
        output / "selection.json",
        {
            "catalog_sha256": sha256(catalog),
            "seed": seed,
            "test_sources": test_count,
            "dev_sources": dev_count,
            "manual_sources": manual_count,
            "manual_template_sha256": sha256(output / "manual-template.jsonl"),
        },
    )
    freeze_queries(catalog, output)
    return {"automatic_queries": len(queries), "manual_sources": len(manual)}


def freeze_queries(catalog, directory):
    directory = Path(directory)
    if (directory / "frozen.json").exists():
        raise ValueError("Already frozen; cannot relabel a benchmark in place")
    known = {row["id"]: row for row in load_catalog(catalog)}
    rows = read_jsonl(directory / "queries.jsonl")
    if not rows or len({r["query_id"] for r in rows}) != len(rows):
        raise ValueError("Queries must have unique query IDs")
    hashes, paper_splits = {}, {}
    for row in rows:
        if not row["reason"].strip() or not row["expected_ids"]:
            raise ValueError("Ground truth needs expected IDs and an explanation")
        if any(i not in known for i in row["expected_ids"]):
            raise ValueError("Unknown expected ID")
        path = image_path(directory / "queries.jsonl", row)
        with Image.open(path) as image:
            digest = pixel_hash(image)
        if any(digest == known[i]["pixel_sha256"] for i in row["expected_ids"]):
            raise ValueError("A new query must differ from its indexed original")
        hashes[row["query_id"]] = sha256(path)
        for i in row["expected_ids"]:
            paper = known[i]["paper_id"].split("v")[0]
            if paper in paper_splits and paper_splits[paper] != row["split"]:
                raise ValueError("Paper leaks between development and evaluation splits")
            paper_splits[paper] = row["split"]
    atomic_json(
        directory / "frozen.json",
        {
            "catalog_sha256": sha256(catalog),
            "queries_sha256": sha256(directory / "queries.jsonl"),
            "image_sha256": hashes,
            "count": len(rows),
        },
    )


def validate_frozen(catalog, directory):
    directory = Path(directory)
    frozen = read_json(directory / "frozen.json")
    if frozen["catalog_sha256"] != sha256(catalog):
        raise ValueError("Benchmark was prepared for another catalog")
    if frozen["queries_sha256"] != sha256(directory / "queries.jsonl"):
        raise ValueError("Query labels changed after freezing")
    rows = read_jsonl(directory / "queries.jsonl")
    for row in rows:
        if frozen["image_sha256"][row["query_id"]] != sha256(
            image_path(directory / "queries.jsonl", row)
        ):
            raise ValueError("Query image changed after freezing")
    return rows


def import_manual(catalog, automatic_dir, screenshots, annotations, output):
    """Import actual PDF screenshots; never synthesize or silently label them as manual."""
    automatic_dir, screenshots, output = map(Path, (automatic_dir, screenshots, output))
    selection = read_json(automatic_dir / "selection.json")
    template = automatic_dir / "manual-template.jsonl"
    if selection["catalog_sha256"] != sha256(catalog) or selection[
        "manual_template_sha256"
    ] != sha256(template):
        raise ValueError("Manual ground truth selection changed")
    if output.exists():
        raise ValueError("Manual output must be a new directory")
    explanations = read_json(annotations)
    rows = read_jsonl(template)
    for row in rows:
        source = screenshots / Path(row["image"]).name
        if not source.is_file() or not explanations.get(row["query_id"], "").strip():
            raise ValueError(f"Missing screenshot or explanation for {row['query_id']}")
    (output / "images").mkdir(parents=True)
    for row in rows:
        shutil.copyfile(screenshots / Path(row["image"]).name, output / row["image"])
        row["reason"] = explanations[row["query_id"]]
    for name in ("capture-provenance.json", "capture-plan.json"):
        provenance = screenshots / name
        if provenance.exists():
            shutil.copyfile(provenance, output / name)
    write_jsonl(output / "queries.jsonl", rows)
    freeze_queries(catalog, output)

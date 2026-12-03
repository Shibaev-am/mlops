"""Build a portable submission bundle only after full-catalog acceptance."""

import tarfile
from pathlib import Path

from .common import atomic_json, image_path, load_catalog, read_json, sha256
from .index import SearchIndex
from .queries import validate_frozen


def bundle(catalog, queries, manual, automatic_run, manual_run, acceptance, output):
    catalog, output = Path(catalog), Path(output)
    root = catalog.parent
    index = SearchIndex(root)
    if index.manifest["count"] != 100_000:
        raise ValueError("Submission requires 100,000 objects; a pilot is not a full result")
    automatic = [r for r in validate_frozen(catalog, queries) if r["split"] == "test"]
    screenshots = [r for r in validate_frozen(catalog, manual) if r["split"] == "manual"]
    if len(automatic) != 900 or len(screenshots) != 20:
        raise ValueError("Submission requires 900 automatic and 20 manual queries")
    for run, suite, split in [(automatic_run, queries, "test"), (manual_run, manual, "manual")]:
        metrics = read_json(Path(run) / "metrics.json")
        if (
            metrics["catalog_sha256"] != sha256(catalog)
            or metrics["split"] != split
            or metrics["query_suite_sha256"] != sha256(Path(suite) / "frozen.json")
        ):
            raise ValueError("Evaluation does not match the submitted catalog and query suite")
    from .evaluate import check_restart

    check_restart(Path(acceptance) / "before.json", Path(acceptance) / "after.json")
    accepted = read_json(Path(acceptance) / "after.json")
    if accepted["catalog_sha256"] != sha256(catalog) or len(accepted["checks"]) < 20:
        raise ValueError("Acceptance checks do not match the submitted catalog")
    if output.exists():
        raise ValueError("Do not overwrite a published bundle")
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        (root / name, Path("data/full") / name)
        for name in (
            "catalog.jsonl",
            "source.json",
            "index.faiss",
            "index.json",
            "embeddings.npy",
            "embedding-state.json",
            "phashes.npy",
            "phashes.json",
        )
    ]
    notice = Path(__file__).resolve().parents[2] / "DATA_NOTICE.md"
    if not notice.is_file():
        raise ValueError("Build the submission from the source checkout with DATA_NOTICE.md")
    paths.append((notice, Path("DATA_NOTICE.md")))
    paths.extend(
        (image_path(catalog, row), Path("data/full") / row["image"])
        for row in load_catalog(catalog)
    )
    for directory, prefix in [
        (queries, "data/queries"),
        (manual, "data/manual"),
        (automatic_run, "runs/test"),
        (manual_run, "runs/manual"),
        (acceptance, "runs/accept-full"),
    ]:
        directory = Path(directory)
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                paths.append((path, Path(prefix) / path.relative_to(directory)))
    temporary = output.with_suffix(output.suffix + ".part")
    with tarfile.open(temporary, "w:gz") as archive:
        for path, relative in paths:
            archive.add(path, arcname=str(relative), recursive=False)
    temporary.replace(output)
    proof = {
        "file": output.name,
        "sha256": sha256(output),
        "bytes": output.stat().st_size,
        "catalog_sha256": sha256(catalog),
        "files": len(paths),
    }
    atomic_json(output.with_suffix(output.suffix + ".sha256.json"), proof)
    return proof

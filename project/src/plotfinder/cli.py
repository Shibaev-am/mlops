"""Explicit, restartable commands: no implicit downloads or training on service startup."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Где я видел этот график? SciCap image retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="Download/verify the original SciCap ZIP")
    fetch.add_argument("--archive", default="data/raw/scicap_data.zip")
    fetch.add_argument("--sha256")
    subset = commands.add_parser(
        "fetch-subset", help="Download original ZIP members via byte ranges"
    )
    subset.add_argument("--cache", default="data/raw")
    subset.add_argument("--output", default="data/raw/extracted")
    subset.add_argument("--candidates", type=int, default=2000, help="0 = all single-panel images")
    subset.add_argument("--with-metadata", action="store_true")
    subset.add_argument("--workers", type=int, default=4)
    extract = commands.add_parser("extract")
    extract.add_argument("--archive", default="data/raw/scicap_data.zip")
    extract.add_argument("--output", default="data/raw/extracted")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--source", default="data/raw/extracted")
    prepare.add_argument("--output", default="data/pilot")
    prepare.add_argument("--count", type=int, default=1000)
    prepare.add_argument("--archive", default="data/raw/scicap_data.zip")
    prepare.add_argument("--allow-missing-titles", action="store_true", help="Pilot only")
    for name in ("embed", "index", "phash", "queries", "manual", "evaluate", "verify", "search"):
        sub = commands.add_parser(name)
        sub.add_argument("--catalog", default="data/pilot/catalog.jsonl")
        if name in ("embed", "evaluate", "verify", "search"):
            sub.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
        if name in ("evaluate", "verify", "search"):
            sub.add_argument("--url", default="localhost:8000")
        if name == "embed":
            sub.add_argument("--batch-size", type=int, default=32)
            sub.add_argument(
                "--workers", type=int, default=1, help="Independent CPU encoder processes"
            )
            sub.add_argument("--threads-per-worker", type=int, default=8)
        if name == "queries":
            sub.add_argument("--output", default="data/queries")
            sub.add_argument("--test-count", type=int, default=100)
            sub.add_argument("--dev-count", type=int, default=20)
            sub.add_argument("--manual-count", type=int, default=20)
        if name == "manual":
            sub.add_argument("--automatic", default="data/queries")
            sub.add_argument("--screenshots", required=True)
            sub.add_argument("--annotations", required=True)
            sub.add_argument("--output", default="data/manual")
        if name == "evaluate":
            sub.add_argument("--queries", default="data/queries")
            sub.add_argument("--output", required=True)
            sub.add_argument("--split", choices=["test", "dev", "manual"], default="test")
        if name == "verify":
            sub.add_argument("--output", required=True)
            sub.add_argument("--count", type=int, default=20)
            sub.add_argument("--expected-count", type=int, default=100_000)
        if name == "search":
            sub.add_argument("image")
    restart = commands.add_parser("check-restart")
    restart.add_argument("before")
    restart.add_argument("after")
    pack = commands.add_parser("bundle", help="Package a fully verified 100k submission")
    pack.add_argument("--catalog", default="data/full/catalog.jsonl")
    pack.add_argument("--queries", default="data/queries")
    pack.add_argument("--manual", default="data/manual")
    pack.add_argument("--automatic-run", default="runs/test")
    pack.add_argument("--manual-run", default="runs/manual")
    pack.add_argument("--acceptance", default="runs/accept-full")
    pack.add_argument("--output", default="dist/plotfinder-data.tar.gz")
    args = parser.parse_args(argv)
    if args.command == "fetch":
        from .data import download_archive

        result = {"sha256": download_archive(args.archive, args.sha256)}
    elif args.command == "fetch-subset":
        from .range_download import fetch_subset

        result = fetch_subset(
            args.cache, args.output, args.candidates, args.with_metadata, args.workers
        )
    elif args.command == "extract":
        from .data import extract_archive

        extract_archive(args.archive, args.output)
        result = {"extracted_to": args.output}
    elif args.command == "prepare":
        from .common import sha256
        from .data import prepare

        archive_hash = sha256(args.archive) if Path(args.archive).is_file() else None
        result = {
            "count": len(
                prepare(
                    args.source, args.output, args.count, archive_hash, args.allow_missing_titles
                )
            )
        }
    elif args.command == "embed":
        from .encoder import embed_catalog

        result = embed_catalog(
            args.catalog, args.batch_size, args.device, args.workers, args.threads_per_worker
        )
    elif args.command == "index":
        from .index import build_index

        result = build_index(args.catalog)
    elif args.command == "phash":
        from .baseline import build_hashes

        build_hashes(args.catalog)
        result = {"phashes": "saved"}
    elif args.command == "queries":
        from .queries import make_queries

        result = make_queries(
            args.catalog, args.output, args.test_count, args.dev_count, args.manual_count
        )
    elif args.command == "manual":
        from .queries import import_manual

        import_manual(args.catalog, args.automatic, args.screenshots, args.annotations, args.output)
        result = {"manual_queries": "frozen"}
    elif args.command == "evaluate":
        from .evaluate import evaluate

        result = evaluate(
            args.catalog, args.queries, args.output, args.url, args.device, args.split
        )
    elif args.command == "verify":
        from .evaluate import verify

        result = verify(
            args.catalog, args.output, args.url, args.device, args.count, args.expected_count
        )
    elif args.command == "check-restart":
        from .evaluate import check_restart

        result = check_restart(args.before, args.after)
    elif args.command == "bundle":
        from .package import bundle

        result = bundle(
            args.catalog,
            args.queries,
            args.manual,
            args.automatic_run,
            args.manual_run,
            args.acceptance,
            args.output,
        )
    elif args.command == "search":
        from .client import SearchClient
        from .common import load_catalog
        from .encoder import Encoder
        from .index import SearchIndex

        # Validate the local catalog/encoder artifact before interpreting remote IDs.
        local = SearchIndex(Path(args.catalog).parent)
        vector = Encoder(args.device).encode_paths([args.image])[0]
        ids = SearchClient(args.url).search(vector).tolist()
        if not local.matches(vector, ids):
            raise ValueError("Remote index differs from local artifacts")
        rows = {r["id"]: r for r in load_catalog(args.catalog)}
        result = {"query": args.image, "neighbor_ids": ids, "neighbors": [rows[i] for i in ids]}
    print(json.dumps(result, ensure_ascii=False, indent=2))

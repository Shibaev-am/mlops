"""Fill missing source ZIP ranges and record a true whole-archive SHA-256.

Optional: the search pipeline only needs the verified subset. Run this after subset
extraction to retain the complete original SciCap release without downloading the
already verified bytes again. Requires additional disk space for the complete ZIP.
"""

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path

from plotfinder.common import atomic_json, read_json, sha256
from plotfinder.data import SCICAP_ARCHIVE_SHA256, SCICAP_URL
from plotfinder.range_download import fetch_range, source_directory


def complete(cache, workers):
    cache = Path(cache)
    target = cache / "scicap_data.zip"
    proof_file = target.with_suffix(".source.json")
    with (cache / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists() and proof_file.exists():
            proof = read_json(proof_file)
            if sha256(target) != proof["sha256"]:
                raise ValueError("Completed source archive changed")
            return proof
        if target.exists():
            raise ValueError("Untracked destination archive; use a clean destination")
        sparse, identity, url = source_directory(cache)
        covered = [(identity["central_directory_offset"], identity["size"])]
        for path in (cache / "ranges").glob("*.json"):
            proof = read_json(path)
            block = path.with_suffix(".bin")
            if sha256(block) != proof["sha256"]:
                raise ValueError("Subset range checksum mismatch")
            covered.append((proof["start"], proof["end"]))
        holes, cursor = [], 0
        for start, end in sorted(covered):
            if cursor < start:
                holes.append((cursor, start))
            cursor = max(cursor, end)
        if cursor != identity["size"]:
            raise ValueError("Incomplete ZIP directory coverage")
        spans = [
            (start, min(start + 32 * 1024**2, end))
            for begin, end in holes
            for start in range(begin, end, 32 * 1024**2)
        ]
        directory = cache / "full-ranges"
        directory.mkdir(exist_ok=True)

        def worker(span):
            start, end = span
            block = directory / f"{start}-{end}.bin"
            checkpoint = block.with_suffix(".json")
            if checkpoint.exists():
                with sparse.open("rb") as stream:
                    stream.seek(start)
                    digest = hashlib.sha256(stream.read(end - start)).hexdigest()
                if digest != read_json(checkpoint)["sha256"]:
                    raise ValueError("Completed source range changed")
                return
            fetch_range(url, start, end, block)
            digest = sha256(block)
            with sparse.open("r+b") as out, block.open("rb") as inp:
                out.seek(start)
                shutil.copyfileobj(inp, out, length=1024**2)
            atomic_json(checkpoint, {"start": start, "end": end, "sha256": digest})
            block.unlink()

        print(
            f"Filling {sum(b - a for a, b in spans) / 1e9:.2f} GB in {len(spans)} spans", flush=True
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker, span) for span in spans]
            for number, future in enumerate(concurrent.futures.as_completed(futures), 1):
                future.result()
                if number % 10 == 0 or number == len(spans):
                    print(f"Completed {number}/{len(spans)} source spans", flush=True)
        digest = sha256(sparse)
        if digest != SCICAP_ARCHIVE_SHA256:
            raise ValueError("Complete archive does not match the pinned SciCap release")
        os.link(sparse, target)
        proof = {
            "url": SCICAP_URL,
            "sha256": digest,
            "bytes": target.stat().st_size,
            "release": "SciCap 2021",
            "license": "CC-BY-NC-SA-4.0",
            "archive_identity": identity,
            "note": "All source bytes present; this is the SHA-256 of the entire ZIP.",
        }
        atomic_json(proof_file, proof)
        return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", default="data/raw")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    print(json.dumps(complete(args.cache, args.workers), indent=2))

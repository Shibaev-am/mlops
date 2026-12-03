"""Read selected original ZIP members via verified HTTP byte ranges.

No alternate dataset or generated images: the original ZIP central directory, CRCs,
source size and downloaded-range hashes identify what was received. A sparse ZIP is
an internal cache and must never be published as a complete source archive.
"""

import concurrent.futures
import fcntl
import shutil
import struct
import time
import zipfile
from pathlib import Path, PurePosixPath

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .common import atomic_json, read_json, sha256
from .data import SCICAP_URL


class RangeResponseError(ValueError):
    """Transient redirect/CDN response which cannot safely be written to the cache."""


def session():
    client = requests.Session()
    client.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=5,
                backoff_factor=1,
                status_forcelist=[429, 500, 502, 503, 504],
            )
        ),
    )
    return client


def fetch_range(url, start, end, destination):
    # urllib3 retries connection setup, but not a body interrupted after headers.
    # Resume that body from the last fully written chunk on a fresh public URL.
    for attempt in range(5):
        try:
            return _fetch_range(url, start, end, destination)
        except (requests.RequestException, RangeResponseError) as error:
            if attempt == 4:
                if isinstance(error, RangeResponseError):
                    raise
                raise RuntimeError(f"Range {start}:{end} failed: {type(error).__name__}") from None
            print(f"Retrying range {start}:{end} after {type(error).__name__}", flush=True)
            time.sleep(2**attempt)


def _fetch_range(url, start, end, destination):
    destination = Path(destination)
    if destination.exists() and destination.stat().st_size == end - start:
        return
    temp = destination.with_suffix(".part")
    received = temp.stat().st_size if temp.exists() else 0
    if received > end - start:
        raise ValueError("Partial range is longer than requested")
    if received == end - start:
        temp.replace(destination)
        return
    resume_at = start + received
    with session() as client:
        with client.get(
            url, headers={"Range": f"bytes={resume_at}-{end - 1}"}, stream=True, timeout=(30, 180)
        ) as response:
            if response.status_code >= 400:
                raise requests.HTTPError(
                    f"Source returned HTTP {response.status_code} for range {start}:{end}"
                )
            expected = f"bytes {resume_at}-{end - 1}/"
            if response.status_code != 206 or not response.headers.get(
                "Content-Range", ""
            ).startswith(expected):
                raise RangeResponseError(
                    f"Server did not honor requested byte range: status {response.status_code}, "
                    f"Content-Range {response.headers.get('Content-Range')!r}; expected {expected}"
                )
            with temp.open("ab" if received else "wb") as out:
                for block in response.iter_content(1024 * 1024):
                    out.write(block)
    if temp.stat().st_size != end - start:
        raise RangeResponseError("Truncated byte range")
    temp.replace(destination)


def source_directory(cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    with session() as client:
        # Dropbox HEAD can omit Content-Length; one byte gives the total explicitly.
        with client.get(
            SCICAP_URL,
            headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
            stream=True,
            timeout=(30, 120),
        ) as probe:
            probe.raise_for_status()
            if probe.status_code != 206:
                raise ValueError("Source does not support byte-range requests")
            size = int(probe.headers["Content-Range"].rsplit("/", 1)[1])
            # Dropbox redirect URLs are short-lived. Resolve from the public URL per request.
            url, etag = SCICAP_URL, probe.headers.get("ETag")
    tail = cache / "zip-tail.bin"
    fetch_range(url, size - 65536, size, tail)
    data = tail.read_bytes()
    pos = data.rfind(b"PK\x06\x06")
    if pos < 0:
        raise ValueError("Expected the SciCap ZIP64 directory")
    record = struct.unpack("<4sQ2H2L4Q", data[pos : pos + 56])
    length, offset = record[-2:]
    central = cache / "zip-central.bin"
    fetch_range(url, offset, offset + length, central)
    identity = {
        "url": SCICAP_URL,
        "size": size,
        "central_directory_offset": offset,
        "central_directory_sha256": sha256(central),
        "tail_sha256": sha256(tail),
        "etag": etag,
    }
    pinned = {
        "size": 19489895219,
        "central_directory_sha256": "ae1ef7693d0d52e42330fc7fa45c51d934c605f98906f38c05163b5bdd1291f4",
        "tail_sha256": "e80bcc1e0251aa6294fa8cfc686f77b7643e65fd881954db1bec51b0c11680e8",
    }
    if any(identity[key] != value for key, value in pinned.items()):
        raise ValueError("Source is not the pinned SciCap 2021 release")
    identity_file = cache / "archive-identity.json"
    if identity_file.exists() and read_json(identity_file) != identity:
        raise ValueError("Remote archive identity changed; use a new cache directory")
    atomic_json(identity_file, identity)
    sparse = cache / "scicap-directory.zip"
    with sparse.open("r+b" if sparse.exists() else "w+b") as stream:
        stream.seek(offset)
        with central.open("rb") as inp:
            shutil.copyfileobj(inp, stream)
        stream.seek(size - len(data))
        stream.write(data)
        stream.truncate(size)
    return sparse, identity, url


def fetch_subset(cache, output, candidate_count=2000, with_metadata=False, workers=4):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".download.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "Another download is using this cache; wait for it to finish"
            ) from error
        return _fetch_subset(cache, output, candidate_count, with_metadata, workers)


def _fetch_subset(cache, output, candidate_count=2000, with_metadata=False, workers=4):
    """0 candidates means all single-panel images plus all captions and metadata.

    Pilot samples follow physical archive order to reduce network traffic; the source
    selection is recorded explicitly. Final prepare still sorts selected figure IDs.
    """
    if candidate_count < 0 or workers < 1:
        raise ValueError("Invalid candidate count or worker count")
    cache, output = Path(cache), Path(output)
    sparse, identity, url = source_directory(cache)
    with zipfile.ZipFile(sparse) as archive:
        entries = [e for e in archive.infolist() if not e.is_dir()]
    images = [e for e in entries if "/SciCap-No-Subfig-Img/" in e.filename]
    images.sort(key=lambda e: e.header_offset)
    if candidate_count:
        images = images[:candidate_count]
    captions = [e for e in entries if "/SciCap-Caption-All/" in e.filename]
    metadata = [e for e in entries if e.filename.endswith("arxiv-metadata-oai-snapshot.json")]
    wanted = captions + images + (metadata if with_metadata or candidate_count == 0 else [])
    # Bound every member by the next local header, including ZIP data descriptors.
    all_headers = sorted(e.header_offset for e in entries)
    end_by_start = dict(zip(all_headers, all_headers[1:] + [identity["central_directory_offset"]]))
    spans = sorted((e.header_offset, end_by_start[e.header_offset]) for e in wanted)
    merged = []
    for start, end in spans:
        if merged and start - merged[-1][1] <= 4096:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    chunk_size = 16 * 1024 * 1024
    ranges = [
        (start, min(start + chunk_size, end))
        for begin, end in merged
        for start in range(begin, end, chunk_size)
    ]
    blocks = cache / "ranges"
    blocks.mkdir(exist_ok=True)

    def worker(span):
        start, end = span
        block = blocks / f"{start}-{end}.bin"
        partial_archive = cache / "scicap_data.zip.part"
        if (
            not block.exists()
            and partial_archive.exists()
            and partial_archive.stat().st_size >= end
        ):
            temp = block.with_suffix(".part")
            with partial_archive.open("rb") as inp, temp.open("wb") as out:
                inp.seek(start)
                remaining = end - start
                while remaining:
                    data = inp.read(min(remaining, 1024 * 1024))
                    if not data:
                        raise ValueError("Partial archive changed during reuse")
                    out.write(data)
                    remaining -= len(data)
            temp.replace(block)
        else:
            fetch_range(url, start, end, block)
        digest = sha256(block)
        proof = block.with_suffix(".json")
        if proof.exists() and read_json(proof)["sha256"] != digest:
            raise ValueError("Cached range was changed")
        atomic_json(proof, {"start": start, "end": end, "sha256": digest})
        with sparse.open("r+b") as out, block.open("rb") as inp:
            out.seek(start)
            shutil.copyfileobj(inp, out, length=1024 * 1024)
        return {"start": start, "end": end, "sha256": digest}

    print(
        f"Fetching {len(ranges)} ranges, {sum(b - a for a, b in ranges) / 1e9:.2f} GB", flush=True
    )
    proofs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, span): span for span in ranges}
        for future in concurrent.futures.as_completed(futures):
            try:
                proofs.append(future.result())
            except Exception as error:
                print(
                    f"Failed range {futures[future]}: {type(error).__name__}: {error}", flush=True
                )
                for pending in futures:
                    pending.cancel()
                raise
            print(f"Verified range {len(proofs)}/{len(ranges)}", flush=True)
    proofs.sort(key=lambda proof: proof["start"])
    output.mkdir(parents=True, exist_ok=True)
    stems = {PurePosixPath(e.filename).stem for e in images}
    image_names = {e.filename for e in images}
    metadata_names = {e.filename for e in metadata}
    extracted = [
        e
        for e in wanted
        if e.filename in image_names
        or e.filename in metadata_names
        or PurePosixPath(e.filename).stem in stems
    ]
    with zipfile.ZipFile(sparse) as archive:
        for entry in extracted:
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Unsafe ZIP path")
            target = output.joinpath(*path.parts)
            if not target.resolve().is_relative_to(output.resolve()):
                raise ValueError("Unsafe output path")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            # ZipFile verifies each uncompressed member's CRC.
            with archive.open(entry) as inp, temporary.open("wb") as out:
                shutil.copyfileobj(inp, out, length=1024 * 1024)
            temporary.replace(target)
    result = {
        "archive_identity": identity,
        "candidate_count": len(images),
        "selection": "first N single-panel entries by ZIP header offset"
        if candidate_count
        else "all single-panel entries",
        "metadata_included": bool(with_metadata or candidate_count == 0),
        "ranges": proofs,
        "complete_archive_sha256": None,
        "note": "Sparse ZIP is not a complete archive. Members verified by original ZIP CRC.",
    }
    atomic_json(output / "scicap_data" / "subset-source.json", result)
    return {
        "candidate_count": len(images),
        "ranges": len(ranges),
        "metadata_included": result["metadata_included"],
    }

"""Download, safely extract and deterministically select SciCap 2021 figures."""

import hashlib
import json
import shutil
import struct
import zipfile
from pathlib import Path, PurePosixPath

import requests
from PIL import Image, ImageOps

from .common import atomic_json, read_json, sha256, write_jsonl

SCICAP_URL = "https://www.dropbox.com/s/t1sjqesl0pynaxo/scicap_data.zip?dl=1"
SCICAP_ARCHIVE_SHA256 = "6f12b9f1a6b545c036bfed6d7bf7e6ea812b1f0d44ed7fda62d44341e86e5455"


def rgb(image):
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        out = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(out, rgba).convert("RGB")
    return image.convert("RGB")


def pixel_hash(image):
    image = rgb(image)
    return hashlib.sha256(struct.pack(">II", *image.size) + image.tobytes()).hexdigest()


def download_archive(destination, expected_sha256=None):
    expected_sha256 = expected_sha256 or SCICAP_ARCHIVE_SHA256
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        part = destination.with_suffix(".zip.part")
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with requests.get(SCICAP_URL, headers=headers, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            if offset and response.status_code == 206:
                if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("Unexpected range response; partial archive kept")
                mode = "ab"
            else:
                mode = "wb"
            with part.open(mode) as stream:
                for chunk in response.iter_content(8 * 1024 * 1024):
                    stream.write(chunk)
        if not zipfile.is_zipfile(part):
            raise ValueError("Download is not a ZIP archive")
        part.replace(destination)
    if not zipfile.is_zipfile(destination):
        raise ValueError("Archive is incomplete or invalid; finish the download first")
    digest = sha256(destination)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError("SciCap archive SHA-256 mismatch")
    atomic_json(
        destination.with_suffix(".source.json"),
        {
            "url": SCICAP_URL,
            "sha256": digest,
            "bytes": destination.stat().st_size,
            "release": "SciCap 2021",
            "license": "CC-BY-NC-SA-4.0",
        },
    )
    return digest


def extract_archive(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for info in source.infolist():
            relative = PurePosixPath(info.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe archive path")
            if info.is_dir():
                continue
            wanted = any(p.startswith("SciCap-") for p in relative.parts)
            wanted |= relative.name == "arxiv-metadata-oai-snapshot.json"
            if not wanted:
                continue
            target = destination.joinpath(*relative.parts)
            if not target.resolve().is_relative_to(destination):
                raise ValueError("Unsafe extraction destination")
            if target.exists() and target.stat().st_size == info.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            with source.open(info) as inp, temporary.open("wb") as out:
                shutil.copyfileobj(inp, out, length=1024 * 1024)
            temporary.replace(target)


def find_root(root):
    root = Path(root)
    if (root / "SciCap-No-Subfig-Img").is_dir():
        return root
    candidates = sorted(root.glob("**/SciCap-No-Subfig-Img"))
    if len(candidates) != 1:
        raise ValueError("Expected one extracted SciCap-No-Subfig-Img directory")
    return candidates[0].parent


def prepare(root, output, count=100_000, archive_sha256=None, allow_missing_titles=False):
    if count < 5:
        raise ValueError("At least five catalog objects are required")
    root, output = find_root(root), Path(output)
    metadata = root / "arxiv-metadata-oai-snapshot.json"
    if not metadata.is_file() and not allow_missing_titles:
        raise ValueError(
            "Missing arXiv metadata; fetch it or explicitly allow title-less pilot data"
        )
    if count >= 100_000 and allow_missing_titles:
        raise ValueError("The full catalog requires article titles")
    if (output / "catalog.jsonl").exists():
        raise ValueError("Use a new output directory; an existing catalog must remain immutable")
    output.mkdir(parents=True, exist_ok=True)
    captions = {p.stem: p for p in sorted((root / "SciCap-Caption-All").rglob("*.json"))}
    selected, seen, rejected = [], set(), []
    for folder, compound in [("SciCap-No-Subfig-Img", False), ("SciCap-Yes-Subfig-Img", True)]:
        candidates = sorted((root / folder).rglob("*.png"), key=lambda p: (p.name, str(p)))
        for path in candidates:
            try:
                with Image.open(path) as im:
                    decoded = rgb(im)
                    decoded.load()
                    digest = pixel_hash(decoded)
                if digest in seen:
                    rejected.append({"figure": path.name, "reason": "duplicate_pixels"})
                    continue
                caption_path = captions.get(path.stem)
                if caption_path is None:
                    raise ValueError("missing caption metadata")
                info = json.loads(caption_path.read_text(encoding="utf-8"))
                paper = info["paper-ID"]
                figure = info["figure-ID"]
                if figure != path.name:
                    raise ValueError("figure-ID does not match image filename")
            except (OSError, ValueError, KeyError) as error:
                rejected.append({"figure": path.name, "reason": str(error)})
                continue
            seen.add(digest)
            relative = f"images/{len(selected):06d}.png"
            (output / "images").mkdir(exist_ok=True)
            # Keep the original PNG bytes; RGB/EXIF/alpha conversion is shared by
            # deduplication and the encoder. Recompressing every PNG adds no information.
            shutil.copyfile(path, output / relative)
            selected.append(
                {
                    "id": len(selected),
                    "figure_id": figure,
                    "paper_id": paper,
                    "title": "",
                    "caption": info.get("0-originally-extracted", ""),
                    "arxiv_url": f"https://arxiv.org/abs/{paper}",
                    "image": relative,
                    "pixel_sha256": digest,
                    "compound": compound,
                }
            )
            if len(selected) == count:
                break
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} unique readable figures; need {count}")
    wanted = {r["paper_id"].split("v")[0] for r in selected}
    titles = {}
    if metadata.is_file():
        with metadata.open(encoding="utf-8") as stream:
            for line in stream:
                info = json.loads(line)
                if info["id"] in wanted:
                    titles[info["id"]] = " ".join(info["title"].split())
    for row in selected:
        row["title"] = titles.get(row["paper_id"].split("v")[0], row["paper_id"])
    write_jsonl(output / "catalog.jsonl", selected)
    write_jsonl(output / "rejected.jsonl", rejected)
    atomic_json(
        output / "source.json",
        {
            "dataset": "SciCap 2021",
            "url": SCICAP_URL,
            "archive_sha256": archive_sha256,
            "subset_source": read_json(root / "subset-source.json")
            if (root / "subset-source.json").exists()
            else None,
            "license": "CC-BY-NC-SA-4.0",
            "count": count,
            "catalog_sha256": sha256(output / "catalog.jsonl"),
            "selection": "single panels first, then compound; figure-ID lexicographic; RGB dedup",
            "image_storage": "original PNG bytes, renamed to the stable integer ID",
            "compound_count": sum(r["compound"] for r in selected),
            "missing_titles": sum(r["title"] == r["paper_id"] for r in selected),
            "rejected_count": len(rejected),
        },
    )
    return selected

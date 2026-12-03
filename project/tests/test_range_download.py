import shutil
import zipfile
from pathlib import Path

import pytest

from plotfinder import range_download
from plotfinder.common import read_json


def test_subset_extracts_original_members_with_provenance(tmp_path, monkeypatch):
    original = tmp_path / "original.zip"
    with zipfile.ZipFile(original, "w", zipfile.ZIP_DEFLATED) as archive:
        for i in range(5):
            archive.writestr(f"scicap_data/SciCap-Caption-All/train/{i}.json", f'{{"id":{i}}}')
        for i in range(5):
            archive.writestr(
                f"scicap_data/SciCap-No-Subfig-Img/train/{i}.png", b"image" + bytes([i])
            )
        archive.writestr("scicap_data/arxiv-metadata-oai-snapshot.json", b"metadata")
    cache = tmp_path / "cache"
    cache.mkdir()
    sparse = cache / "sparse.zip"
    shutil.copyfile(original, sparse)
    with zipfile.ZipFile(original) as archive:
        central_offset = archive.start_dir
    identity = {"url": "unit-test", "central_directory_offset": central_offset}
    monkeypatch.setattr(range_download, "source_directory", lambda _: (sparse, identity, "test"))

    def fake_range(url, start, end, destination):
        with original.open("rb") as stream:
            stream.seek(start)
            Path(destination).write_bytes(stream.read(end - start))

    monkeypatch.setattr(range_download, "fetch_range", fake_range)
    result = range_download.fetch_subset(cache, tmp_path / "out", candidate_count=2, workers=2)
    assert result["candidate_count"] == 2
    assert result["metadata_included"] is False
    root = tmp_path / "out" / "scicap_data"
    assert len(list((root / "SciCap-No-Subfig-Img").rglob("*.png"))) == 2
    assert len(list((root / "SciCap-Caption-All").rglob("*.json"))) == 2
    assert not (root / "arxiv-metadata-oai-snapshot.json").exists()
    proof = read_json(root / "subset-source.json")
    assert proof["complete_archive_sha256"] is None
    assert proof["ranges"][0]["sha256"]


def test_range_response_cannot_silently_download_full_archive(tmp_path, monkeypatch):
    class Response:
        status_code = 200
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

    class Client(Response):
        def get(self, *args, **kwargs):
            return Response()

    monkeypatch.setattr(range_download, "session", Client)
    monkeypatch.setattr(range_download.time, "sleep", lambda _: None)
    with pytest.raises(ValueError, match="byte range"):
        range_download.fetch_range("test", 10, 20, tmp_path / "range.bin")
    assert not (tmp_path / "range.bin").exists()


def test_concurrent_download_cannot_corrupt_sparse_archive(tmp_path):
    import fcntl

    with (tmp_path / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another download"):
            range_download.fetch_subset(tmp_path, tmp_path / "out")


def test_finished_partial_range_is_promoted_without_network(tmp_path, monkeypatch):
    part = tmp_path / "range.part"
    part.write_bytes(b"abcde")
    monkeypatch.setattr(range_download, "session", lambda: pytest.fail("Unexpected network"))
    target = tmp_path / "range.bin"
    range_download.fetch_range("test", 10, 15, target)
    assert target.read_bytes() == b"abcde"
    assert not part.exists()


def test_interrupted_response_resumes_at_written_byte(tmp_path, monkeypatch):
    import requests

    offsets = []

    class Response:
        status_code = 206

        def __init__(self, start):
            self.start = start
            self.headers = {"Content-Range": f"bytes {start}-14/100"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_content(self, size):
            if self.start == 10:
                yield b"ab"
                raise requests.ConnectionError("broken stream")
            yield b"cde"

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, url, headers, **kwargs):
            start = int(headers["Range"].split("=")[1].split("-")[0])
            offsets.append(start)
            return Response(start)

    monkeypatch.setattr(range_download, "session", Client)
    monkeypatch.setattr(range_download.time, "sleep", lambda _: None)
    target = tmp_path / "range.bin"
    range_download.fetch_range("test", 10, 15, target)
    assert offsets == [10, 12]
    assert target.read_bytes() == b"abcde"

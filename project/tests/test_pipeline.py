import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from plotfinder.common import image_path, load_catalog, read_jsonl, sha256
from plotfinder.data import extract_archive, pixel_hash, prepare
from plotfinder.encoder import preprocess_image
from plotfinder.index import SearchIndex
from plotfinder.queries import freeze_queries, make_queries, validate_frozen


def test_letterbox_preserves_edges_and_alpha():
    image = Image.new("RGBA", (400, 100), (255, 0, 0, 255))
    image.putpixel((0, 0), (0, 0, 0, 0))
    processed = preprocess_image(image)
    assert processed.size == (224, 224)
    assert processed.getpixel((100, 0)) == (255, 255, 255)
    assert processed.getpixel((0, 112))[0] > 200
    assert processed.getpixel((223, 112))[0] > 200


def test_pixel_hash_includes_shape():
    assert pixel_hash(Image.new("RGB", (2, 6))) != pixel_hash(Image.new("RGB", (3, 4)))


def test_zip_slip_is_rejected(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../SciCap-x/escape.png", b"bad")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_archive(archive, tmp_path / "out")
    assert not (tmp_path / "SciCap-x").exists()


def test_prepare_deterministic_dedup_and_compound_fallback(tmp_path):
    root = tmp_path / "scicap"
    captions = root / "SciCap-Caption-All" / "Train"
    captions.mkdir(parents=True)
    for i in range(7):
        folder = "SciCap-No-Subfig-Img" if i < 5 else "SciCap-Yes-Subfig-Img"
        directory = root / folder / "Train"
        directory.mkdir(parents=True, exist_ok=True)
        name = f"1001.{i:04d}v1-Figure1.png"
        Image.new("RGB", (10, 12), (max(0, i - 1) * 30, 0, 0)).save(directory / name)
        (captions / name.replace(".png", ".json")).write_text(
            json.dumps(
                {
                    "paper-ID": f"1001.{i:04d}v1",
                    "figure-ID": name,
                    "0-originally-extracted": "Caption",
                }
            )
        )
    (root / "arxiv-metadata-oai-snapshot.json").write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"1001.{i:04d}",
                    "title": f"Paper {i}",
                }
            )
            for i in range(7)
        )
    )
    one = prepare(root, tmp_path / "one", count=6, archive_sha256="test")
    two = prepare(root, tmp_path / "two", count=6, archive_sha256="test")
    assert one == two
    assert len({r["pixel_sha256"] for r in one}) == 6
    assert sum(r["compound"] for r in one) == 2
    assert one[0]["title"] == "Paper 0"
    with pytest.raises(ValueError, match="immutable"):
        prepare(root, tmp_path / "one", count=6)


def test_noncontiguous_ids_roundtrip_and_invalid_request_recovery(index_artifacts):
    catalog, values = index_artifacts
    search = SearchIndex(catalog.parent)
    for row, vector in zip(load_catalog(catalog), values):
        assert search.search(vector)[0] == row["id"]
    for invalid in [
        np.zeros(383, np.float32),
        values[0].astype(np.float64),
        np.full(384, np.nan, np.float32),
        np.zeros(384, np.float32),
    ]:
        with pytest.raises(ValueError):
            search.search(invalid)
        assert search.search(values[0])[0] == 3


def test_corrupt_index_rejected(index_artifacts):
    catalog, _ = index_artifacts
    with (catalog.parent / "index.faiss").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        SearchIndex(catalog.parent)


def test_top5_validation_rejects_reordering_and_unknown_ids(index_artifacts):
    catalog, values = index_artifacts
    index = SearchIndex(catalog.parent)
    correct = index.search(values[0])
    assert index.matches(values[0], correct)
    assert not index.matches(values[0], correct[::-1])
    wrong = correct.copy()
    wrong[-1] = 999999
    assert not index.matches(values[0], wrong)
    wrong[-1] = wrong[0]
    assert not index.matches(values[0], wrong)


def test_tied_boundary_does_not_allow_dropping_the_best_match(index_artifacts):
    import faiss

    catalog, _ = index_artifacts
    index = SearchIndex(catalog.parent)
    # Six candidates with a tie at the top-five boundary; all other scores are lower.
    values = np.zeros((24, 384), dtype=np.float32)
    values[:, 0] = [1, 0.9, 0.8, 0.7, 0.6, 0.6] + [0] * 18
    values[:, 1] = np.sqrt(1 - values[:, 0] ** 2)
    ids = np.asarray([r["id"] for r in load_catalog(catalog)], dtype=np.int64)
    index.index = faiss.IndexIDMap2(faiss.IndexFlatIP(384))
    index.index.add_with_ids(values, ids)
    query = values[0]
    assert index.matches(query, ids[[0, 1, 2, 3, 4]])
    assert index.matches(query, ids[[0, 1, 2, 3, 5]])
    assert not index.matches(query, ids[[1, 2, 3, 4, 5]])


def test_pilot_cannot_be_packaged_as_full_submission(index_artifacts, tmp_path):
    from plotfinder.package import bundle

    catalog, _ = index_artifacts
    with pytest.raises(ValueError, match="100,000 objects"):
        bundle(catalog, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path, tmp_path / "out.tgz")
    assert not (tmp_path / "out.tgz").exists()


def test_queries_are_disjoint_deterministic_and_frozen(catalog, tmp_path):
    first, second = tmp_path / "q1", tmp_path / "q2"
    for path in [first, second]:
        make_queries(catalog, path, test_count=3, dev_count=2, manual_count=2)
    rows = validate_frozen(catalog, first)
    assert len(rows) == 45
    assert sha256(first / "queries.jsonl") == sha256(second / "queries.jsonl")
    test = {r["paper_id"] for r in rows if r["split"] == "test"}
    dev = {r["paper_id"] for r in rows if r["split"] == "dev"}
    manual = {r["paper_id"] for r in read_jsonl(first / "manual-template.jsonl")}
    assert not test & dev and not manual & (test | dev)
    with pytest.raises(ValueError, match="Already frozen"):
        freeze_queries(catalog, first)
    with image_path(first / "queries.jsonl", rows[0]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        validate_frozen(catalog, first)


def test_baseline_and_hand_calculated_metrics(catalog):
    from plotfinder.baseline import HashSearch, build_hashes
    from plotfinder.evaluate import hits

    build_hashes(catalog)
    baseline = HashSearch(catalog)
    row = load_catalog(catalog)[5]
    with Image.open(image_path(catalog, row)) as image:
        assert baseline.search(image)[0] == row["id"]
    assert hits([9, 8, 7, 6, 5], [7, 100]) == {"hit1": 0, "hit5": 1}
    assert hits([9, 8, 7, 6, 5], [100]) == {"hit1": 0, "hit5": 0}
    # A completed baseline can be reused, but a damaged cache must not be trusted.
    build_hashes(catalog)
    with (catalog.parent / "phashes.npy").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        build_hashes(catalog)


def test_missing_partial_checkpoint_does_not_restart_with_zeroes(catalog):
    from plotfinder.common import ENCODER_SPEC, atomic_json
    from plotfinder.encoder import embed_catalog

    atomic_json(
        catalog.parent / "embedding-state.json",
        {
            "spec": {"catalog_sha256": sha256(catalog), "encoder": ENCODER_SPEC, "device": "cpu"},
            "next_row": 10,
        },
    )
    with pytest.raises(ValueError, match="missing its partial"):
        embed_catalog(catalog)
    assert not (catalog.parent / "embeddings.partial.npy").exists()


def test_manual_requires_all_real_screenshots(catalog, tmp_path):
    from plotfinder.queries import import_manual

    automatic = tmp_path / "auto"
    make_queries(catalog, automatic, test_count=2, dev_count=1, manual_count=2)
    explanations = tmp_path / "explanations.json"
    explanations.write_text("{}")
    with pytest.raises(ValueError, match="Missing screenshot"):
        import_manual(catalog, automatic, tmp_path, explanations, tmp_path / "manual")
    assert not (tmp_path / "manual").exists()


def test_restart_comparison(tmp_path):
    from plotfinder.common import atomic_json
    from plotfinder.evaluate import check_restart

    first, second = tmp_path / "a.json", tmp_path / "b.json"
    payload = {
        "catalog_sha256": "a",
        "index_sha256": "b",
        "checks": [{"id": 8}],
        "invalid_dimension_rejected": True,
        "healthy_after_error": True,
    }
    atomic_json(first, payload)
    atomic_json(second, payload)
    assert check_restart(first, second)["restart_checks_match"]
    payload["index_sha256"] = "different"
    atomic_json(second, payload)
    with pytest.raises(AssertionError, match="differ"):
        check_restart(first, second)

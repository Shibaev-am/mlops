"""FAISS artifact validation and the search contract (no PyTorch dependency)."""

from pathlib import Path

import faiss
import numpy as np

from .common import DIM, ENCODER_SPEC, atomic_json, load_catalog, read_json, sha256


def build_index(catalog):
    catalog = Path(catalog)
    root = catalog.parent
    rows = load_catalog(catalog)
    state = read_json(root / "embedding-state.json")
    if state["spec"]["catalog_sha256"] != sha256(catalog):
        raise ValueError("Catalog differs from encoded catalog")
    if state["spec"]["encoder"] != ENCODER_SPEC or state["next_row"] != len(rows):
        raise ValueError("Embeddings are incomplete or have a different encoder")
    if sha256(root / "embeddings.npy") != state["embeddings_sha256"]:
        raise ValueError("Embedding checksum mismatch")
    vectors = np.load(root / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    if vectors.shape != (len(rows), DIM) or vectors.dtype != np.float32:
        raise ValueError("Unexpected embedding shape or dtype")
    if not np.isfinite(vectors).all() or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-4
    ):
        raise ValueError("Vectors must be finite and L2-normalized")
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(DIM))
    ids = np.asarray([row["id"] for row in rows], dtype=np.int64)
    index.add_with_ids(vectors, ids)
    temp = root / "index.faiss.tmp"
    faiss.write_index(index, str(temp))
    temp.replace(root / "index.faiss")
    manifest = {
        "count": len(rows),
        "dim": DIM,
        "unique_ids": len(set(ids.tolist())),
        "metric": "cosine via normalized inner product",
        "encoder": ENCODER_SPEC,
        "catalog_sha256": sha256(catalog),
        "index_sha256": sha256(root / "index.faiss"),
        "embeddings_sha256": state["embeddings_sha256"],
    }
    atomic_json(root / "index.json", manifest)
    return manifest


class SearchIndex:
    def __init__(self, artifact_dir):
        root = Path(artifact_dir)
        self.manifest = read_json(root / "index.json")
        if self.manifest["encoder"] != ENCODER_SPEC:
            raise ValueError("Index and client encoder contracts differ")
        if sha256(root / "index.faiss") != self.manifest["index_sha256"]:
            raise ValueError("Index checksum mismatch")
        if sha256(root / "catalog.jsonl") != self.manifest["catalog_sha256"]:
            raise ValueError("Catalog checksum mismatch")
        self.index = faiss.read_index(str(root / "index.faiss"))
        rows = load_catalog(root / "catalog.jsonl")
        expected = {r["id"] for r in rows}
        self.ids = expected
        if not isinstance(self.index, faiss.IndexIDMap2):
            raise ValueError("Expected IndexIDMap2")
        actual = faiss.vector_to_array(self.index.id_map).tolist()
        if (
            self.index.d != DIM
            or self.index.ntotal < 5
            or self.index.ntotal != self.manifest["count"]
            or len(actual) != len(expected)
            or set(actual) != expected
            or self.index.metric_type != faiss.METRIC_INNER_PRODUCT
        ):
            raise ValueError("Index IDs, count, dimension or metric mismatch")

    def search(self, embedding):
        if not isinstance(embedding, np.ndarray) or embedding.dtype != np.float32:
            raise ValueError("EMBEDDING must be FP32")
        if embedding.shape != (DIM,):
            raise ValueError(f"EMBEDDING must have shape [{DIM}]")
        if not np.isfinite(embedding).all() or not np.isclose(
            np.linalg.norm(embedding), 1, atol=1e-4
        ):
            raise ValueError("EMBEDDING must be finite and L2-normalized")
        _, ids = self.index.search(np.ascontiguousarray(embedding[None]), 5)
        return ids[0]

    def matches(self, embedding, neighbors, tolerance=1e-6):
        """Validate top-5, allowing FP32 ties across Mac/BLAS and Linux/SIMD."""
        local = self.search(embedding)
        neighbors = np.asarray(neighbors)
        if neighbors.shape != (5,) or len(set(neighbors.tolist())) != 5:
            return False
        if not set(neighbors.tolist()).issubset(self.ids):
            return False
        if np.array_equal(local, neighbors):
            return True
        scores, _ = self.index.search(embedding[None], 5)
        actual = np.asarray(
            [
                float(np.dot(embedding, self.index.reconstruct(int(identity))))
                for identity in neighbors
            ]
        )
        return bool(
            np.allclose(actual, scores[0], rtol=0, atol=tolerance)
            and np.all(np.diff(actual) <= tolerance)
        )

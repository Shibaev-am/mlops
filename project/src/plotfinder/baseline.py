"""64-bit pHash baseline, outside the Triton model repository."""

import time
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

from .common import atomic_json, image_path, load_catalog, read_json, sha256
from .encoder import preprocess_image


def phash(image):
    return np.packbits(imagehash.phash(preprocess_image(image), hash_size=8).hash.reshape(-1))


def build_hashes(catalog):
    catalog = Path(catalog)
    if (catalog.parent / "phashes.json").exists():
        HashSearch(catalog)  # Verify the completed cache before reusing it.
        return
    started = time.perf_counter()
    hashes = []
    for row in load_catalog(catalog):
        with Image.open(image_path(catalog, row)) as image:
            hashes.append(phash(image))
    partial = catalog.parent / "phashes.partial.npy"
    np.save(partial, np.stack(hashes), allow_pickle=False)
    partial.replace(catalog.parent / "phashes.npy")
    atomic_json(
        catalog.parent / "phashes.json",
        {
            "catalog_sha256": sha256(catalog),
            "hashes_sha256": sha256(catalog.parent / "phashes.npy"),
            "method": "imagehash.phash(hash_size=8); shared square/224 preprocessing",
            "elapsed_seconds": time.perf_counter() - started,
        },
    )


class HashSearch:
    def __init__(self, catalog):
        catalog = Path(catalog)
        manifest = read_json(catalog.parent / "phashes.json")
        if manifest["catalog_sha256"] != sha256(catalog):
            raise ValueError("pHash catalog mismatch")
        if manifest["hashes_sha256"] != sha256(catalog.parent / "phashes.npy"):
            raise ValueError("pHash checksum mismatch")
        self.ids = np.asarray([r["id"] for r in load_catalog(catalog)], dtype=np.int64)
        self.hashes = np.load(catalog.parent / "phashes.npy", allow_pickle=False)
        if self.hashes.shape != (len(self.ids), 8) or self.hashes.dtype != np.uint8:
            raise ValueError("pHash shape or dtype mismatch")
        self.bits = np.asarray([i.bit_count() for i in range(256)], dtype=np.uint8)

    def search(self, image):
        distances = self.bits[np.bitwise_xor(self.hashes, phash(image))].sum(axis=1)
        return self.ids[np.lexsort((self.ids, distances))[:5]]

"""One versioned preprocessing/encoding implementation for all image clients."""

import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .common import (
    ENCODER_SPEC,
    MODEL_ID,
    MODEL_REVISION,
    atomic_json,
    image_path,
    load_catalog,
    read_json,
    sha256,
)
from .data import rgb


def preprocess_image(image):
    image = rgb(image)
    side = max(image.size)
    padded = ImageOps.expand(
        image,
        (
            (side - image.width) // 2,
            (side - image.height) // 2,
            (side - image.width + 1) // 2,
            (side - image.height + 1) // 2,
        ),
        fill="white",
    )
    return padded.resize((224, 224), Image.Resampling.BICUBIC)


class Encoder:
    def __init__(self, device="cpu"):
        import torch
        from transformers import AutoModel

        self.torch, self.device = torch, device
        self.model = (
            AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_safetensors=True)
            .to(device)
            .eval()
        )

    def encode(self, images):
        arrays = [np.asarray(preprocess_image(im), dtype=np.float32) / 255 for im in images]
        values = np.stack(arrays)
        values = values - np.array([0.485, 0.456, 0.406], dtype=np.float32)
        values /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = self.torch.from_numpy(values.transpose(0, 3, 1, 2).copy()).to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(pixel_values=tensor).last_hidden_state[:, 0]
            outputs = self.torch.nn.functional.normalize(outputs, dim=1)
        vectors = outputs.cpu().numpy().astype(np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError("Encoder produced non-finite vectors")
        return vectors

    def encode_paths(self, paths):
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(rgb(image))
        return self.encode(images)


def _init_cpu_worker(threads):
    import torch

    global _worker_encoder
    torch.set_num_threads(threads)
    _worker_encoder = Encoder("cpu")


def _encode_cpu_paths(paths):
    return _worker_encoder.encode_paths(paths)


def embed_catalog(catalog, batch_size=32, device="cpu", workers=1, threads_per_worker=8):
    import psutil

    if batch_size < 1 or workers < 1 or threads_per_worker < 1:
        raise ValueError("Batch size, workers and threads must be positive")
    if workers > 1 and device != "cpu":
        raise ValueError("Multiple encoder workers are supported only on CPU")
    catalog = Path(catalog)
    rows = load_catalog(catalog)
    root = catalog.parent
    target = root / "embeddings.npy"
    state_file = root / "embedding-state.json"
    spec = {"catalog_sha256": sha256(catalog), "encoder": ENCODER_SPEC, "device": device}
    if state_file.exists():
        state = read_json(state_file)
        if state["spec"] != spec:
            raise ValueError("Embedding checkpoint has a different catalog, encoder or device")
        if state["next_row"] == len(rows) and target.exists():
            if sha256(target) != state.get("embeddings_sha256"):
                raise ValueError("Completed embeddings were changed")
            return state
    else:
        if target.exists() or (root / "embeddings.partial.npy").exists():
            raise ValueError("Untracked embedding file; use a clean artifact directory")
        state = {"spec": spec, "next_row": 0, "elapsed_seconds": 0, "peak_rss_bytes": 0}
        atomic_json(state_file, state)
    partial = root / "embeddings.partial.npy"
    if state["next_row"] and not partial.exists():
        raise ValueError("Checkpoint is missing its partial vector file")
    vectors = np.lib.format.open_memmap(
        partial,
        mode="r+" if partial.exists() else "w+",
        dtype=np.float32,
        shape=(len(rows), ENCODER_SPEC["dim"]),
    )
    if vectors.shape != (len(rows), ENCODER_SPEC["dim"]) or vectors.dtype != np.float32:
        raise ValueError("Partial embedding shape or dtype mismatch")
    process = psutil.Process()
    execution = {
        "batch_size": batch_size,
        "workers": workers,
        "threads_per_worker": threads_per_worker,
    }
    if state.get("execution", execution) != execution:
        raise ValueError("Resume with the original batch size and worker configuration")
    state["execution"] = execution
    starts = range(state["next_row"], len(rows), batch_size)
    batches = (
        [image_path(catalog, r) for r in rows[start : start + batch_size]] for start in starts
    )
    with ExitStack() as stack:
        if workers > 1:
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=workers,
                    mp_context=get_context("spawn"),
                    initializer=_init_cpu_worker,
                    initargs=(threads_per_worker,),
                )
            )
            results = pool.map(_encode_cpu_paths, batches)
        else:
            encoder = Encoder(device)
            results = (encoder.encode_paths(paths) for paths in batches)
        stack.enter_context(closing(results))
        for start in starts:
            began = time.perf_counter()
            end = min(start + batch_size, len(rows))
            vectors[start:end] = next(results)
            vectors.flush()
            state["next_row"] = end
            state["elapsed_seconds"] += time.perf_counter() - began
            rss = process.memory_info().rss
            for child in process.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            state["peak_rss_bytes"] = max(state["peak_rss_bytes"], rss)
            atomic_json(state_file, state)
            print(f"Encoded {end}/{len(rows)}", flush=True)
    del vectors
    # Persist the checksum before the rename, so interruption cannot leave an
    # apparently completed target without its checksum.
    state["embeddings_sha256"] = sha256(partial)
    atomic_json(state_file, state)
    partial.replace(target)
    return state

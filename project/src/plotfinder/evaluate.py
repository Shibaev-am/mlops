"""Measured retrieval results and HTML evidence; no invented metrics or explanations."""

import html
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .baseline import HashSearch
from .client import SearchClient
from .common import atomic_json, image_path, load_catalog, read_json, sha256, write_jsonl
from .data import rgb
from .encoder import Encoder
from .index import SearchIndex
from .queries import validate_frozen


def hits(neighbors, expected):
    relevant = set(expected)
    return {"hit1": int(neighbors[0] in relevant), "hit5": int(bool(set(neighbors[:5]) & relevant))}


def aggregate(results):
    groups = defaultdict(list)
    for row in results:
        groups[f"{row['kind']}/{row['level']}"].append(row)
        groups["overall"].append(row)
    return {
        group: {
            "queries": len(rows),
            **{
                f"{method}_{metric}": float(np.mean([r[method][metric] for r in rows]))
                for method in ("dino", "phash")
                for metric in ("hit1", "hit5")
            },
            **{
                f"{field}_{quantile}": float(np.percentile([r[field] for r in rows], q))
                for field in ("encode_ms", "network_search_ms", "phash_total_ms")
                for quantile, q in (("p50", 50), ("p95", 95))
            },
        }
        for group, rows in groups.items()
    }


def evaluate(catalog, queries, output, url="localhost:8000", device="cpu", split="test"):
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new run directory; previous results are immutable")
    query_rows = [r for r in validate_frozen(catalog, queries) if r["split"] == split]
    if not query_rows:
        raise ValueError(f"No queries in split {split}")
    known = {r["id"] for r in load_catalog(catalog)}
    index = SearchIndex(Path(catalog).parent)
    baseline, encoder, client = HashSearch(catalog), Encoder(device), SearchClient(url)
    if not client.ready():
        raise RuntimeError("Triton is not ready")
    # Prove the remote server uses this artifact, not just the same vector dimension.
    check = np.load(Path(catalog).parent / "embeddings.npy", mmap_mode="r")[0].copy()
    if not index.matches(check, client.search(check)):
        raise ValueError("Server does not return this catalog's expected neighbors")
    output.mkdir(parents=True)
    results = []
    for number, query in enumerate(query_rows):
        with Image.open(image_path(Path(queries) / "queries.jsonl", query)) as opened:
            image = rgb(opened)
        started = time.perf_counter()
        vector = encoder.encode([image])[0]
        encoded = time.perf_counter()
        found = client.search(vector).tolist()
        searched = time.perf_counter()
        hashes = baseline.search(image).tolist()
        hashed = time.perf_counter()
        if not set(found).issubset(known):
            raise ValueError("Server returned IDs outside the catalog")
        exact = np.array_equal(index.search(vector), found)
        if not exact and not index.matches(vector, found):
            raise ValueError("Remote neighbors differ from the evaluated local index")
        results.append(
            {
                **query,
                "dino": {"ids": found, **hits(found, query["expected_ids"])},
                "phash": {"ids": hashes, **hits(hashes, query["expected_ids"])},
                "encode_ms": (encoded - started) * 1000,
                "network_search_ms": (searched - encoded) * 1000,
                "phash_total_ms": (hashed - searched) * 1000,
                "local_server_top5_exact": bool(exact),
            }
        )
        if (number + 1) % 25 == 0:
            print(f"Evaluated {number + 1}/{len(query_rows)}", flush=True)
    write_jsonl(output / "results.jsonl", results)
    summary = {
        "catalog_sha256": sha256(catalog),
        "index": index.manifest,
        "query_suite_sha256": sha256(Path(queries) / "frozen.json"),
        "split": split,
        "device": device,
        "platform": platform.platform(),
        "local_server_exact_matches": sum(r["local_server_top5_exact"] for r in results),
        "local_server_float32_ties": sum(not r["local_server_top5_exact"] for r in results),
        "metrics": aggregate(results),
    }
    atomic_json(output / "metrics.json", summary)
    write_report(catalog, queries, results, summary, output)
    return summary


def verify(catalog, output, url="localhost:8000", device="cpu", count=20, expected_count=100_000):
    """End-to-end acceptance. Encodes source images again; rejects ambiguous self matches."""
    rows = load_catalog(catalog)
    if len(rows) != expected_count:
        raise ValueError(f"Expected full catalog count {expected_count}, got {len(rows)}")
    if count < 10:
        raise ValueError("At least ten self retrieval checks are required")
    local, client, encoder = SearchIndex(Path(catalog).parent), SearchClient(url), Encoder(device)
    known = {r["id"] for r in rows}
    checks, ambiguous = [], []
    for row in rows:
        vector = encoder.encode_paths([image_path(catalog, row)])[0]
        scores, ids = local.index.search(vector[None], 5)
        if abs(float(scores[0, 0] - scores[0, 1])) <= 1e-6:
            ambiguous.append(row["id"])
            continue
        found = client.search(vector)
        if (
            int(found[0]) != row["id"]
            or not set(found.tolist()).issubset(known)
            or not local.matches(vector, found)
        ):
            raise AssertionError(f"Self retrieval/local-server equality failed for ID {row['id']}")
        checks.append(
            {
                "id": row["id"],
                "neighbors": found.tolist(),
                "local_server_top5_exact": bool(np.array_equal(ids[0], found)),
            }
        )
        if len(checks) == count:
            break
    if len(checks) != count:
        raise AssertionError("Not enough unambiguous objects for self retrieval")
    from tritonclient.utils import InferenceServerException

    try:
        client.search(np.zeros(383, dtype=np.float32))
    except InferenceServerException:
        invalid_rejected = True
    else:
        raise AssertionError("Triton accepted dimension 383")
    after_error = client.search(vector).tolist()
    if after_error != checks[-1]["neighbors"]:
        raise AssertionError("Server changed response after an invalid request")
    result = {
        "catalog_count": len(rows),
        "catalog_sha256": sha256(catalog),
        "index_sha256": local.manifest["index_sha256"],
        "checks": checks,
        "ambiguous_skipped": ambiguous,
        "invalid_dimension_rejected": invalid_rejected,
        "healthy_after_error": True,
    }
    atomic_json(output, result)
    return result


def check_restart(before, after):
    first, second = read_json(before), read_json(after)
    fields = (
        "catalog_sha256",
        "index_sha256",
        "checks",
        "invalid_dimension_rejected",
        "healthy_after_error",
    )
    if any(first[field] != second[field] for field in fields):
        raise AssertionError("Acceptance checks differ after server restart")
    return {"restart_checks_match": True, "checks": len(first["checks"])}


def select_cases(results, limit=6):
    groups = defaultdict(list)
    for row in results:
        groups[(row["dino"]["hit5"], row["phash"]["hit5"])].append(row)
    chosen = []
    while len(chosen) < limit and any(groups.values()):
        for key in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            if groups[key] and len(chosen) < limit:
                chosen.append(groups[key].pop(0))
    return chosen


def write_report(catalog, queries, results, summary, output, observations=None):
    import base64

    def thumbnail(path):
        import io

        with Image.open(path) as source:
            image = rgb(source)
            image.thumbnail((600, 420))
            stream = io.BytesIO()
            image.save(stream, "PNG")
        return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()

    rows = {r["id"]: r for r in load_catalog(catalog)}
    parts = [
        '<!doctype html><html lang="ru"><meta charset="utf-8">',
        "<title>Где я видел этот график? — результаты</title>",
        "<style>body{font:16px system-ui;max-width:1300px;margin:40px auto;padding:20px}"
        ".grid{display:flex;flex-wrap:wrap;gap:12px}.card{width:230px}img{max-width:100%}"
        "table{border-collapse:collapse}td,th{padding:10px;border:1px solid #ccc}</style>",
        "<h1>Где я видел этот график?</h1>",
        "<p>Поиск исходного изображения в фиксированном каталоге. "
        "Время pHash включает вычисление хеша и поиск; DINO — отдельно энкодер и сеть.</p>",
        "<table><tr><th>Искажение</th><th>N</th><th>DINO Hit@1 / Hit@5</th>"
        "<th>pHash Hit@1 / Hit@5</th></tr>",
    ]
    for group, metrics in summary["metrics"].items():
        parts.append(
            f"<tr><td>{html.escape(group)}</td><td>{metrics['queries']}</td>"
            f"<td>{metrics['dino_hit1']:.3f} / {metrics['dino_hit5']:.3f}</td>"
            f"<td>{metrics['phash_hit1']:.3f} / {metrics['phash_hit5']:.3f}</td></tr>"
        )
    parts.append("</table><h2>Шесть случаев для разбора</h2>")
    cases = select_cases(results)
    for case in cases:
        parts.append(
            f"<h3>{html.escape(case['query_id'])}</h3>"
            f"<p>Ожидаемые ID: {case['expected_ids']}; "
            f"DINO Hit@5={case['dino']['hit5']}, pHash Hit@5={case['phash']['hit5']}</p>"
            '<div class="grid"><div class="card" style="width:360px"><p>Запрос</p>'
            f'<img alt="Запрос" src="{thumbnail(image_path(Path(queries) / "queries.jsonl", case))}">'
            "</div>"
        )
        for expected in case["expected_ids"]:
            original = rows[expected]
            parts.append(
                '<div class="card" style="width:360px">'
                f'<p>Исходник, ID {expected}</p><img alt="Исходник {expected}" '
                f'src="{thumbnail(image_path(catalog, original))}">'
                f"<p>{html.escape(original['title'])}</p>"
                f'<a href="{html.escape(original["arxiv_url"], quote=True)}">arXiv</a></div>'
            )
        parts.append("</div>")
        for method in ("dino", "phash"):
            parts.append(f'<h4>{method}</h4><div class="grid">')
            for identity in case[method]["ids"]:
                row = rows[identity]
                parts.append(
                    f'<div class="card"><img alt="ID {identity}" '
                    f'src="{thumbnail(image_path(catalog, row))}">'
                    f"<p>ID {identity}: {html.escape(row['title'])}</p>"
                    f'<a href="{html.escape(row["arxiv_url"], quote=True)}">arXiv</a></div>'
                )
            parts.append("</div>")
        note = (observations or {}).get(case["query_id"])
        if note:
            parts.append(f"<p>{html.escape(note)}</p>")
        else:
            parts.append(
                "<p><em>Визуальную причину успеха или ошибки нужно записать после просмотра; "
                "автоматического объяснения здесь нет.</em></p>"
            )
    parts.append("</html>")
    (Path(output) / "report.html").write_text("\n".join(parts), encoding="utf-8")
    write_jsonl(Path(output) / "cases.jsonl", cases)

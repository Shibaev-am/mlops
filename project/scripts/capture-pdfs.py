"""Render manually chosen PDF regions; never infer labels from search results.

Plan format: [{"query_id": "manual-123", "page": 4,
              "box": [60, 120, 470, 390], "reason": "Figure 2 with caption and margin"}]
Boxes are [left, top, right, bottom] in PDF points (72 per inch), chosen after
visually inspecting the page. Put the exact paper version at PDF_DIR/PAPER_ID.pdf.
Requires Poppler's pdftoppm on PATH. This helper does not run retrieval.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from plotfinder.common import atomic_json, read_json, read_jsonl, sha256


def capture(template, plan, pdfs, output, dpi=144):
    template, plan, pdfs, output = map(Path, (template, plan, pdfs, output))
    selection = read_json(template.parent / "selection.json")
    if sha256(template) != selection["manual_template_sha256"]:
        raise ValueError("Manual selection has changed")
    rows = {r["query_id"]: r for r in read_jsonl(template)}
    captures = read_json(plan)
    if len(captures) != len(rows) or {c["query_id"] for c in captures} != set(rows):
        raise ValueError("Capture plan must cover every frozen manual query exactly once")
    if output.exists():
        raise ValueError("Use a new screenshot directory")
    for item in captures:
        row = rows[item["query_id"]]
        pdf = pdfs / f"{row['paper_id']}.pdf"
        if not pdf.is_file() or not item["reason"].strip() or item["page"] < 1:
            raise ValueError(f"Missing PDF, page or explanation: {item['query_id']}")
    version = subprocess.run(["pdftoppm", "-v"], capture_output=True, text=True, check=True)
    output.mkdir(parents=True)
    shutil.copyfile(plan, output / "capture-plan.json")
    provenance, annotations = [], {}
    for item in captures:
        row = rows[item["query_id"]]
        pdf = pdfs / f"{row['paper_id']}.pdf"
        with tempfile.TemporaryDirectory() as work:
            prefix = Path(work) / "page"
            subprocess.run(
                [
                    "pdftoppm",
                    "-f",
                    str(item["page"]),
                    "-l",
                    str(item["page"]),
                    "-r",
                    str(dpi),
                    "-singlefile",
                    "-png",
                    str(pdf),
                    str(prefix),
                ],
                check=True,
                capture_output=True,
            )
            with Image.open(prefix.with_suffix(".png")) as image:
                box = [round(v * dpi / 72) for v in item["box"]]
                if len(box) != 4 or not (
                    0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height
                ):
                    raise ValueError(f"Capture box outside page: {item['query_id']}")
                target = output / Path(row["image"]).name
                image.crop(box).convert("RGB").save(target)
        annotations[item["query_id"]] = item["reason"]
        provenance.append(
            {
                **item,
                "paper_id": row["paper_id"],
                "source_url": f"https://arxiv.org/pdf/{row['paper_id']}",
                "pdf_sha256": sha256(pdf),
                "image_sha256": sha256(target),
                "dpi": dpi,
            }
        )
    atomic_json(output / "annotations.json", annotations)
    atomic_json(
        output / "capture-provenance.json",
        {
            "template_sha256": sha256(template),
            "plan_sha256": sha256(plan),
            "renderer": (version.stdout + version.stderr).splitlines()[0],
            "captures": provenance,
        },
    )
    return {"captures": len(provenance), "output": str(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", default="data/queries/manual-template.jsonl")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--pdfs", required=True)
    parser.add_argument("--output", default="data/screenshots")
    args = parser.parse_args()
    print(json.dumps(capture(args.template, args.plan, args.pdfs, args.output)))

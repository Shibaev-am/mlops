# SciCap data notice

Source: [SciCap 2021](https://github.com/tingyaohsu/SciCap), by Ting-Yao Hsu,
C. Lee Giles and Ting-Hao Huang, *SciCap: Generating Captions for Scientific Figures*,
Findings of EMNLP 2021, pages 3258-3264.

The dataset authors distribute SciCap for non-commercial use under
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Keep this attribution and license reference with redistributed dataset artifacts.

Original arXiv paper and figure identifiers are preserved in `catalog.jsonl`.
This project preserves selected source PNGs, decodes RGB pixels to remove exact duplicates,
and creates reduced, JPEG-compressed and cropped query variants. PDF screenshots
retain the corresponding paper identifiers and capture annotations.

Model: [DINOv2 small](https://huggingface.co/facebook/dinov2-small), Apache-2.0.
Weights are downloaded separately from the pinned Hugging Face revision.

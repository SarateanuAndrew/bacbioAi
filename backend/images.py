"""
Image lookup: maps retrieved LlamaIndex nodes to their source PDF page images.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

IMAGE_INDEX_PATH = Path("data/images/index.json")

_index: dict | None = None


def _load_index() -> dict:
    global _index
    if _index is None:
        if IMAGE_INDEX_PATH.exists():
            _index = json.loads(IMAGE_INDEX_PATH.read_text(encoding="utf-8"))
        else:
            _index = {}
    return _index


def get_all_images_for_nodes(nodes: list) -> list[str]:
    """Return all images from the pages of retrieved nodes (one per unique path)."""
    index = _load_index()
    if not index:
        return []

    seen: set[str] = set()
    results: list[str] = []

    for node in nodes:
        meta = node.metadata
        file_name = meta.get("file_name", "")
        page_num_raw = meta.get("page_num")

        if not file_name or page_num_raw is None:
            continue

        page_num = str(int(page_num_raw))

        for img_path in index.get(file_name, {}).get(page_num, []):
            if img_path in seen:
                continue
            seen.add(img_path)
            # Normalize Windows backslashes to forward slashes for cross-platform compatibility
            p = Path(img_path.replace("\\", "/"))
            if not p.exists():
                continue
            ext = p.suffix.lstrip(".")
            b64 = base64.b64encode(p.read_bytes()).decode()
            results.append(f"data:image/{ext};base64,{b64}")

    return results

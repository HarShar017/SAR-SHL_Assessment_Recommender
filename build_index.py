"""build_index.py

Step 3 of the SHL Assessment Recommender build.

Builds the in-memory retrieval backbone artifacts:
- `catalog.index`      FAISS IndexFlatIP (exact cosine similarity via unit vectors)
- `catalog_items.pkl`  Pickle of the ordered catalog item dicts; position i in the
                       list corresponds to vector i in the FAISS index.

This script is intended to be run once during setup (or in CI) and the API
process will load these artifacts at startup.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _load_catalog(path: Path) -> list[dict[str, Any]]:
    """Load processed catalog JSON and validate basic structure."""

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise ValueError("catalog_processed.json must be a JSON array of objects")

    return data  # type: ignore[return-value]


def _coerce_augmented_text(item: dict[str, Any], idx: int) -> str:
    """Get augmented_text for embedding.

    Contract: do NOT skip items. If augmented_text is empty/whitespace, embed a
    single space and print a warning.
    """

    raw = item.get("augmented_text", "")
    text = str(raw).strip()
    if not text:
        print(
            f"WARNING: item index {idx} has empty augmented_text; embedding a single space",
            file=sys.stderr,
        )
        return " "
    return text


def build_index(catalog_items: list[dict[str, Any]]):
    """Create a FAISS IndexFlatIP and add normalized embeddings.

    Normalization path:
    - Use `SentenceTransformer.encode(..., normalize_embeddings=True)` to return
      unit-length vectors.
    - Do NOT call `faiss.normalize_L2()` afterwards to avoid double-normalization.
    """

    from sentence_transformers import SentenceTransformer

    try:
        import faiss  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "faiss import failed. Ensure faiss-cpu is installed."
        ) from e

    texts = [_coerce_augmented_text(it, i) for i, it in enumerate(catalog_items)]

    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    if not isinstance(emb, np.ndarray):
        emb = np.asarray(emb)

    if emb.ndim != 2:
        raise ValueError(f"Expected embedding array with shape (n, dim); got {emb.shape}")

    # FAISS expects float32.
    emb = emb.astype("float32", copy=False)

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    return index, dim


def _write_outputs(out_dir: Path, index, catalog_items: list[dict[str, Any]]) -> tuple[Path, Path]:
    """Write index and catalog items as separate artifacts."""

    try:
        import faiss  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "faiss import failed. Ensure faiss-cpu is installed."
        ) from e

    out_dir.mkdir(parents=True, exist_ok=True)

    index_path = out_dir / "catalog.index"
    items_path = out_dir / "catalog_items.pkl"

    faiss.write_index(index, str(index_path))

    with items_path.open("wb") as f:
        pickle.dump(catalog_items, f)

    return index_path, items_path


def _validate(index, dim: int, catalog_items: list[dict[str, Any]]) -> list[tuple[str, bool, str]]:
    """Run post-build validation checks."""

    from sentence_transformers import SentenceTransformer

    try:
        import faiss  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "faiss import failed. Ensure faiss-cpu is installed."
        ) from e

    results: list[tuple[str, bool, str]] = []

    # a) Index dimension equals 384.
    expected_dim = 384
    ok_a = dim == expected_dim
    results.append((
        "a) Index dimension equals 384",
        ok_a,
        f"dim={dim}",
    ))

    # b) Index total vectors equals len(catalog_items).
    ok_b = index.ntotal == len(catalog_items)
    results.append((
        "b) Index total vectors equals len(catalog_items)",
        ok_b,
        f"ntotal={index.ntotal} len(items)={len(catalog_items)}",
    ))

    # c) Sanity search query.
    try:
        model = SentenceTransformer("all-MiniLM-L6-v2")
        q = model.encode(
            ["Java developer mid-level"],
            batch_size=64,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        scores, idxs = index.search(q, 1)
        top_i = int(idxs[0][0]) if idxs.size else -1
        top_name = (
            str(catalog_items[top_i].get("name"))
            if 0 <= top_i < len(catalog_items)
            else "<none>"
        )
        results.append((
            "c) Sanity query runs and prints top item name",
            top_i >= 0,
            f"top_name={top_name} score={float(scores[0][0]) if scores.size else 'n/a'}",
        ))
    except Exception as e:  # pragma: no cover
        results.append((
            "c) Sanity query runs and prints top item name",
            False,
            f"error={e}",
        ))

    # d) Every item has non-empty url.
    missing_urls = [i for i, it in enumerate(catalog_items) if not str(it.get("url", "")).strip()]
    ok_d = len(missing_urls) == 0
    results.append((
        "d) Every item has a non-empty url",
        ok_d,
        "ok" if ok_d else f"missing_url_indexes={missing_urls[:10]}",
    ))

    # e) Every item has non-empty name.
    missing_names = [i for i, it in enumerate(catalog_items) if not str(it.get("name", "")).strip()]
    ok_e = len(missing_names) == 0
    results.append((
        "e) Every item has a non-empty name",
        ok_e,
        "ok" if ok_e else f"missing_name_indexes={missing_names[:10]}",
    ))

    # f) Every item has a test_type field.
    missing_test_type = [i for i, it in enumerate(catalog_items) if "test_type" not in it]
    ok_f = len(missing_test_type) == 0
    results.append((
        "f) Every item has a test_type field",
        ok_f,
        "ok" if ok_f else f"missing_test_type_indexes={missing_test_type[:10]}",
    ))

    return results


def main() -> None:
    """CLI entry point."""

    parser = argparse.ArgumentParser(description="Build FAISS index for SHL catalog")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory (default: script directory)",
    )
    parser.add_argument(
        "--catalog",
        type=str,
        default=None,
        help="Path to catalog_processed.json (default: alongside this script)",
    )

    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    catalog_path = Path(args.catalog).resolve() if args.catalog else (script_dir / "catalog_processed.json")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else script_dir

    if not catalog_path.exists():
        raise FileNotFoundError(f"Catalog file not found: {catalog_path}")

    catalog_items = _load_catalog(catalog_path)

    index, dim = build_index(catalog_items)
    index_path, items_path = _write_outputs(out_dir, index, catalog_items)

    print(f"Index built: {index.ntotal} vectors, dim=384")
    print(f"Wrote: {index_path.name}")
    print(f"Wrote: {items_path.name}")

    checks = _validate(index, dim, catalog_items)
    for label, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"{status} — {label} ({detail})")


if __name__ == "__main__":
    main()

"""retriever.py

Step 5 of the SHL Assessment Recommender build.

This module owns the deterministic retrieval pipeline between constraint
extraction (LLM call #1) and reply generation (LLM call #2).

Constraints in, catalog items out — no LLM calls, no HTTP.

Key responsibilities:
- Load FAISS index, ordered catalog items, embedding model at startup
- Run cosine-similarity search (IndexFlatIP with normalized vectors)
- Apply hard filters with "do not over-filter" safeguards
- Apply soft reranking
- Enforce pillar diversity
- Apply conditional OPQ32r default prior
- Apply explicit include/exclude overrides
- Enforce URL whitelist on every return
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from extractor import Constraints
from schemas import Recommendation


logger = logging.getLogger(__name__)


# Resources loaded at startup (lifetime of the process)
_index = None
_items: list[dict[str, Any]] | None = None
_model = None

VALID_URLS: set[str] = set()

OPQ32R_NAME = "Occupational Personality Questionnaire OPQ32r"


def load_resources(
    index_path: str | Path = "catalog.index",
    items_path: str | Path = "catalog_items.pkl",
) -> None:
    """Load FAISS index, catalog items, and embedding model.

    Must be called once at application startup before any retrieve() call.
    Raises RuntimeError if any resource fails to load.
    """

    global _index, _items, _model, VALID_URLS

    try:
        import faiss  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError("Failed to import faiss; ensure faiss-cpu is installed") from e

    ip = Path(index_path).resolve()
    itp = Path(items_path).resolve()

    if not ip.exists():
        raise RuntimeError(f"FAISS index file not found: {ip}")
    if not itp.exists():
        raise RuntimeError(f"Catalog items pickle not found: {itp}")

    try:
        _index = faiss.read_index(str(ip))
    except Exception as e:
        raise RuntimeError(f"Failed to read FAISS index from {ip}") from e

    try:
        with itp.open("rb") as f:
            items = pickle.load(f)
    except Exception as e:
        raise RuntimeError(f"Failed to load catalog items from {itp}") from e

    if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
        raise RuntimeError("catalog_items.pkl must contain a list of dict items")

    _items = items

    try:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as e:
        raise RuntimeError("Failed to load sentence-transformers model") from e

    VALID_URLS = {str(item.get("url")).strip() for item in _items if str(item.get("url", "")).strip()}

    if not VALID_URLS:
        raise RuntimeError("VALID_URLS is empty after loading catalog items")


def _ensure_initialized() -> None:
    if _index is None or _items is None or _model is None:
        raise RuntimeError("Retriever not initialized")


def _name_matches(haystack: str, needle: str) -> bool:
    """Case-insensitive substring match."""

    return needle.lower() in haystack.lower()


def _item_is_k_only(test_type: str) -> bool:
    return test_type.strip() == "K"


def _item_has_type(item: dict[str, Any], code: str) -> bool:
    return code in str(item.get("test_type", ""))


def _apply_exclude_names(
    candidates: list[dict[str, Any]],
    exclude_names: list[str],
) -> list[dict[str, Any]]:
    if not exclude_names:
        return candidates

    lowered = [n.lower() for n in exclude_names if n.strip()]

    out: list[dict[str, Any]] = []
    for c in candidates:
        name = str(c["item"].get("name", ""))
        if any(ex in name.lower() for ex in lowered):
            continue
        out.append(c)
    return out


def _apply_duration_filter(
    candidates: list[dict[str, Any]],
    max_minutes: int | None,
) -> list[dict[str, Any]]:
    if max_minutes is None:
        return candidates

    filtered = [
        c
        for c in candidates
        if (c["item"].get("duration_minutes") is None)
        or (int(c["item"].get("duration_minutes")) <= max_minutes)
    ]

    # Skip this filter if it over-filters.
    if len(filtered) < 5:
        return candidates
    return filtered


def _apply_language_filter(
    candidates: list[dict[str, Any]],
    languages_required: list[str],
) -> list[dict[str, Any]]:
    if not languages_required:
        return candidates

    req = [l.lower().strip() for l in languages_required if l.strip()]
    if not req:
        return candidates

    def _candidate_ok(item: dict[str, Any]) -> bool:
        langs = item.get("languages") or []
        langs_s = " ".join([str(x) for x in langs]).lower()
        return any(r in langs_s for r in req)

    filtered = [c for c in candidates if _candidate_ok(c["item"])]

    if len(filtered) < 5:
        return candidates
    return filtered


def _rerank(
    candidates: list[dict[str, Any]],
    constraints: Constraints,
) -> list[dict[str, Any]]:
    """Compute rerank_score and sort descending."""

    include_names_lower = [n.lower() for n in constraints.include_names if n.strip()]

    out: list[dict[str, Any]] = []
    for c in candidates:
        item = c["item"]
        base = float(c.get("score", 0.0))

        test_type = str(item.get("test_type", ""))

        # level_bonus
        level_bonus = 0.0
        if constraints.seniority:
            levels = item.get("job_levels") or []
            if any(str(lv).lower() == constraints.seniority.lower() for lv in levels):
                level_bonus = 0.15

        # personality_bonus
        personality_bonus = 0.0
        if ("P" in test_type) and (constraints.include_personality is not False):
            personality_bonus = 0.20

        # cognitive_bonus
        cognitive_bonus = 0.0
        if ("A" in test_type) and (constraints.include_cognitive is not False):
            cognitive_bonus = 0.15

        # include_name_bonus
        include_name_bonus = 0.0
        name = str(item.get("name", ""))
        if include_names_lower and any(n in name.lower() for n in include_names_lower):
            include_name_bonus = 0.30

        # gap_penalty
        gap_penalty = 0.0
        if constraints.catalog_gap and str(item.get("test_type", "")).strip() == "K":
            gap_penalty = -0.10

        rerank_score = base + level_bonus + personality_bonus + cognitive_bonus + include_name_bonus + gap_penalty

        out.append({"item": item, "score": base, "rerank_score": rerank_score})

    out.sort(key=lambda x: x["rerank_score"], reverse=True)
    return out


def _enforce_diversity(sorted_candidates: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Ensure top_k isn't all K-only by inserting one non-K item if available."""

    if top_k <= 0:
        return []

    top = sorted_candidates[:top_k]
    if not top:
        return []

    if all(_item_is_k_only(str(c["item"].get("test_type", ""))) for c in top):
        # Find the highest-ranked non-K in the remaining pool.
        replacement = next(
            (
                c
                for c in sorted_candidates[top_k:]
                if not _item_is_k_only(str(c["item"].get("test_type", "")))
            ),
            None,
        )
        if replacement is not None:
            # Replace the last slot.
            top[-1] = replacement

    return top


def _find_opq32r_item() -> dict[str, Any] | None:
    """Locate OPQ32r in the full catalog by name match."""

    if _items is None:
        return None

    for it in _items:
        name = str(it.get("name", ""))
        if "opq32r" in name.lower():
            return it
    return None


def _total_known_duration_minutes(items: list[dict[str, Any]]) -> int:
    total = 0
    for it in items:
        dm = it.get("duration_minutes")
        if dm is None:
            continue
        try:
            total += int(dm)
        except Exception:
            continue
    return total


def _apply_opq32r_prior(
    selected: list[dict[str, Any]],
    constraints: Constraints,
    top_k: int,
) -> list[dict[str, Any]]:
    """Apply conditional OPQ32r default prior per rulebook."""

    # Skip conditions.
    if constraints.include_personality is False:
        return selected

    if any(_name_matches(str(n), "opq32r") for n in constraints.exclude_names):
        return selected

    if any("opq32r" in str(it.get("name", "")).lower() for it in selected):
        return selected

    opq = _find_opq32r_item()
    if opq is None:
        logger.warning("OPQ32r prior requested but OPQ32r not found in catalog items")
        return selected

    # Duration constraint: OPQ assumed 25 minutes.
    if constraints.max_duration_minutes is not None:
        known = _total_known_duration_minutes(selected)
        if known + 25 > constraints.max_duration_minutes:
            return selected

    # Include.
    if len(selected) < top_k:
        return selected + [opq]

    # Replace lowest-ranked non-P, non-A item (dispensable K-type).
    def dispensable(it: dict[str, Any]) -> bool:
        tt = str(it.get("test_type", ""))
        return ("P" not in tt) and ("A" not in tt)

    selected_copy = list(selected)
    replace_idx = None
    for i in range(len(selected_copy) - 1, -1, -1):
        if dispensable(selected_copy[i]):
            replace_idx = i
            break

    if replace_idx is None:
        # If everything is P/A, replace the last.
        replace_idx = len(selected_copy) - 1

    selected_copy[replace_idx] = opq
    return selected_copy


def _apply_include_names_overrides(
    selected: list[dict[str, Any]],
    constraints: Constraints,
    top_k: int,
) -> list[dict[str, Any]]:
    if not constraints.include_names:
        return selected

    selected_names = [str(it.get("name", "")).lower() for it in selected]

    def already_present(name_query: str) -> bool:
        q = name_query.lower()
        return any(q in n for n in selected_names)

    def find_in_catalog(name_query: str) -> dict[str, Any] | None:
        if _items is None:
            return None
        q = name_query.lower().strip()
        for it in _items:
            nm = str(it.get("name", "")).lower()
            if q and q in nm:
                return it
        return None

    out = list(selected)

    for requested in constraints.include_names:
        if not requested.strip():
            continue
        if already_present(requested):
            continue
        found = find_in_catalog(requested)
        if found is None:
            logger.warning("include_names requested '%s' but no catalog match was found", requested)
            continue

        if len(out) < top_k:
            out.append(found)
        else:
            out = [found] + out[:-1]

        # refresh selected_names
        selected_names = [str(it.get("name", "")).lower() for it in out]

    return out


def _validate_urls(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Final URL whitelist enforcement.

    This must run on every returned set.
    """

    if not VALID_URLS:
        # If resources loaded correctly, this won't happen.
        logger.error("VALID_URLS is empty; returning empty recommendations")
        return []

    out: list[dict[str, Any]] = []
    for it in items:
        url = str(it.get("url", "")).strip()
        if url not in VALID_URLS:
            logger.warning("Removed item due to invalid URL (not in whitelist): %r", it.get("name"))
            continue
        out.append(it)
    return out


def retrieve(constraints: Constraints, top_k: int = 10) -> list[dict[str, Any]]:
    """Return up to top_k catalog items for the given constraints.

    Pipeline:
      1. Embed free_text → query vector
      2. ANN search: retrieve top_n candidates (top_n = min(len(_items), 40))
      3. Apply hard metadata filters to candidates
      4. Apply soft reranking score
      5. Enforce pillar diversity
      6. Apply conditional OPQ32r prior
      7. Apply include_names overrides
      8. Validate URLs against VALID_URLS whitelist
      9. Return top_k items (default 10)

    Returns [] if retrieval fails (with logging).
    """

    _ensure_initialized()  # raises RuntimeError if not init
    top_k = max(1, min(int(top_k), 10))

    try:
        # STEP 1 — embed
        query_text = (constraints.free_text or "").strip()
        if not query_text:
            if constraints.role:
                query_text = f"{constraints.role} assessment"
            else:
                query_text = "general workplace assessment"

        vec = _model.encode(  # type: ignore[union-attr]
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        # STEP 2 — search
        top_n = min(len(_items), 40)  # type: ignore[arg-type]
        scores, idxs = _index.search(vec, top_n)  # type: ignore[union-attr]

        candidates: list[dict[str, Any]] = [
            {"item": _items[i], "score": float(scores[0][j])}  # type: ignore[index]
            for j, i in enumerate(idxs[0])
            if int(i) >= 0
        ]

        # STEP 3 — hard filters
        # a) exclude_names always applies
        candidates = _apply_exclude_names(candidates, constraints.exclude_names)

        # b) duration filter with safeguard
        candidates = _apply_duration_filter(candidates, constraints.max_duration_minutes)

        # c) language filter with safeguard
        candidates = _apply_language_filter(candidates, constraints.languages_required)

        if not candidates:
            return []

        # STEP 4 — soft rerank
        reranked = _rerank(candidates, constraints)

        # STEP 5 — diversity
        top = _enforce_diversity(reranked, top_k)

        selected_items = [c["item"] for c in top]

        # STEP 6 — OPQ32r prior
        selected_items = _apply_opq32r_prior(selected_items, constraints, top_k)

        # STEP 7 — include_names overrides
        selected_items = _apply_include_names_overrides(selected_items, constraints, top_k)

        # cap strictly
        selected_items = selected_items[:top_k]

        # STEP 8 — URL whitelist
        selected_items = _validate_urls(selected_items)

        # STEP 9 — return
        return selected_items[:top_k]

    except Exception as e:
        logger.exception("Retrieval failed: %s", e)
        return []


def format_recommendations(items: list[dict[str, Any]]) -> list[Recommendation]:
    """Convert retriever output to Recommendation schema objects.

    Validates each item against the Recommendation model.
    Skips items that fail validation and logs them.
    """

    out: list[Recommendation] = []

    for it in items:
        try:
            rec = Recommendation(
                name=str(it.get("name", "")),
                url=str(it.get("url", "")),
                test_type=str(it.get("test_type", "")),
            )
            out.append(rec)
        except Exception as e:
            logger.warning("Skipping invalid recommendation item: %r (error=%s)", it.get("name"), e)
            continue

    return out

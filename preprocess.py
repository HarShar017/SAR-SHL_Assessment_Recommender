"""preprocess.py

Step 1 of the SHL Assessment Recommender build.

Reads the raw SHL product catalog from `shl_product_catalog.json` (project root),
normalizes/augments it into `catalog_processed.json` for downstream indexing.

Key outputs per item:
- name: string
- url: string (must exist in raw data)
- description: string (may be empty)
- keys_verbose: list[str] (human-readable pillars/categories)
- test_type: str (comma-joined codes, e.g. "K" or "K,S")
- job_levels: list[str] (normalized levels: entry/graduate/general/mid/manager/director/executive)
- languages: list[str]
- duration_minutes: int | null
- keyword_tags: list[str]
- augmented_text: str (for embeddings)

This script fails loudly on structural issues in the raw data.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


RAW_FILENAME = "shl_product_catalog.json"
OUT_FILENAME = "catalog_processed.json"


TEST_TYPE_MAP: dict[str, str] = {
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Ability & Aptitude": "A",
    "Simulations": "S",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
}

LEVEL_MAP: dict[str, str] = {
    "Entry-Level": "entry",
    "Graduate": "graduate",
    "General Population": "general",
    "Mid-Professional": "mid",
    "Professional Individual Contributor": "mid",
    "Front Line Manager": "manager",
    "Supervisor": "manager",
    "Manager": "manager",
    "Director": "director",
    "Executive": "executive",
}


_DURATION_RE = re.compile(r"=\s*(?:max\s*)?(\d+)")


def _read_json(path: Path) -> Any:
    """Read and parse JSON from a file."""

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Any) -> None:
    """Write JSON deterministically for diffs."""

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def _as_list(x: Any) -> list[Any]:
    """Normalize a possibly-scalar field into a list."""

    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def parse_duration_minutes(duration_raw: Any) -> int | None:
    """Parse duration integers from raw duration strings.

    Rules: Extract integer with pattern r"= (?:max )?(\\d+)".
    Anything else (Variable, empty, missing) -> None.
    """

    if duration_raw is None:
        return None
    if isinstance(duration_raw, (int, float)):
        # Raw might already be numeric.
        return int(duration_raw)

    s = str(duration_raw).strip()
    if not s:
        return None

    m = _DURATION_RE.search(s)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


_TOKEN_RE = re.compile(r"[A-Za-z0-9\+\#\-\.]+")


def auto_extract_tags(name: str, description: str) -> list[str]:
    """Auto-extract lightweight keyword tags from name/description.

    This is intentionally simple and deterministic; retrieval quality will mainly
    come from `augmented_text`, but tags help with domain synonyms.
    """

    text = f"{name} {description}".lower()
    tokens = _TOKEN_RE.findall(text)

    stop = {
        "the",
        "and",
        "or",
        "for",
        "with",
        "to",
        "of",
        "in",
        "on",
        "a",
        "an",
        "assessment",
        "test",
        "tests",
        "skill",
        "skills",
        "ability",
        "abilities",
        "new",
        "shl",
    }

    tags: set[str] = set()

    # Keep tokens that are meaningful enough.
    for t in tokens:
        if len(t) < 3:
            continue
        if t in stop:
            continue
        if t.isdigit():
            continue
        tags.add(t)

    # Normalize common tech spellings.
    if "javascript" in text or "js" in tokens:
        tags.update({"javascript", "js"})
    if "typescript" in text or "ts" in tokens:
        tags.update({"typescript", "ts"})
    if "c#" in text or "csharp" in text:
        tags.update({"c#", "csharp"})
    if "c++" in text or "cpp" in text:
        tags.update({"c++", "cpp"})
    if "node.js" in text or "node" in tokens:
        tags.update({"node", "nodejs"})

    return sorted(tags)


def hand_engineered_tags(name: str) -> list[str]:
    """Return hand-engineered tags for specified high-signal items.

    Matching is name-based (case-insensitive substring checks) to remain robust
    to minor catalog naming changes.
    """

    n = name.lower()

    # OPQ32r
    if "opq32" in n:
        return [
            "personality",
            "behavior",
            "workstyle",
            "leadership",
            "teamwork",
            "motivation",
            "fit",
            "opq",
            "opq32r",
        ]

    # Verify G+
    if "verify g" in n or "verify g+" in n or "g+" in n:
        return [
            "cognitive",
            "reasoning",
            "general ability",
            "aptitude",
            "iq proxy",
            "g+",
            "inductive",
            "deductive",
            "numerical",
        ]

    # Verify Interactive Numerical
    if "verify" in n and "interactive" in n and "numerical" in n:
        return [
            "numerical reasoning",
            "interactive",
            "data interpretation",
            "charts",
            "tables",
            "analytics",
            "quantitative",
        ]

    # Graduate Scenarios
    if "graduate" in n and "scenario" in n:
        return [
            "graduate",
            "entry level",
            "situational judgement",
            "sjt",
            "workplace scenarios",
        ]

    # DSI — Dependability and Safety Instrument
    if "dependability and safety" in n or (
        "dsi" in n.split() or n.strip().endswith("(dsi)") or n.strip() == "dsi"
    ):
        return [
            "dependability",
            "safety",
            "reliability",
            "integrity",
            "rule compliance",
            "conscientiousness",
            "frontline",
            "industrial",
            "manufacturing",
            "safety behavior",
            "dsi",
        ]

    # SVAR — Spoken Verbal Assessment of Reading
    if "svar" in n:
        return [
            "svar", "spoken english", "verbal communication",
            "language screen", "accent", "pronunciation",
            "contact center", "call center", "customer service",
            "high volume", "voice", "us accent", "english screen",
            "inbound", "phone screen",
        ]

    # Contact Center Call Simulation
    if "contact center" in n and ("call" in n or "simulation" in n):
        return [
            "contact center", "call center", "customer service",
            "voice", "simulation", "roleplay", "inbound calls",
            "phone", "customer support", "entry level",
        ]

    # Entry Level Customer Service
    if "entry level customer" in n or ("customer serv" in n and "entry" in n):
        return [
            "entry level", "customer service", "retail",
            "contact center", "call center", "frontline",
            "customer support", "service representative",
        ]

    # Customer Service Phone Simulation
    if "customer service phone" in n:
        return [
            "customer service", "phone", "simulation",
            "contact center", "call center", "inbound",
            "voice", "entry level", "frontline",
        ]

    # Global Skills Assessment
    if "global skills assessment" in n:
        return [
            "global skills", "workplace skills", "professional skills",
            "foundation skills", "sales", "competency", "reskilling",
            "talent audit", "development", "upskilling",
        ]

    # Global Skills Development Report
    if "global skills development" in n:
        return [
            "global skills", "development report", "reskilling",
            "talent development", "sales development", "upskilling",
            "learning", "growth", "development",
        ]

    # OPQ MQ Sales Report
    if "opq mq sales" in n or ("sales report" in n and "opq" in n):
        return [
            "sales", "sales report", "personality", "motivation",
            "opq", "sales behavior", "sales performance",
            "sales manager", "individual contributor", "mq",
        ]

    # Sales Transformation
    if "sales transformation" in n:
        return [
            "sales", "sales transformation", "digital sales",
            "sales performance", "individual contributor",
            "sales manager", "personality", "behavior",
            "sales effectiveness", "b2b", "account management",
        ]

    # Sales Profiler / Sales Interview Guide
    if "sales profiler" in n or "sales interview" in n:
        return [
            "sales", "sales hiring", "sales assessment",
            "interview guide", "profiler", "sales selection",
        ]

    # HIPAA
    if "hipaa" in n:
        return [
            "hipaa", "healthcare", "health information",
            "patient records", "compliance", "security",
            "medical records", "privacy", "healthcare admin",
            "hospital", "clinic", "protected health information",
        ]

    # Medical Terminology
    if "medical terminology" in n:
        return [
            "medical", "healthcare", "terminology", "clinical",
            "medical vocabulary", "patient care", "hospital",
            "healthcare admin", "medical records",
        ]

    # Microsoft Excel 365
    if "microsoft excel 365" in n or ("excel 365" in n):
        return [
            "excel", "microsoft excel", "spreadsheet", "office 365",
            "microsoft 365", "simulation", "data entry",
            "admin", "office skills", "excel simulation",
        ]

    # Microsoft Word 365
    if "microsoft word 365" in n or ("word 365" in n):
        return [
            "word", "microsoft word", "document", "office 365",
            "microsoft 365", "simulation", "word processing",
            "admin", "office skills", "word simulation",
        ]

    # MS Excel (New) basic
    if n == "ms excel (new)" or (n.startswith("ms excel") and "365" not in n):
        return [
            "excel", "microsoft excel", "spreadsheet",
            "office skills", "admin", "data entry",
        ]

    # MS Word (New) basic
    if n == "ms word (new)" or (n.startswith("ms word") and "365" not in n):
        return [
            "word", "microsoft word", "document", "word processing",
            "office skills", "admin",
        ]

    # SQL
    if n == "sql (new)" or (n.startswith("sql") and "nosql" not in n):
        return [
            "sql", "database", "relational database", "queries",
            "backend", "data", "mysql", "postgresql",
            "developer", "software engineer",
        ]

    # Docker
    if "docker" in n:
        return [
            "docker", "containerization", "devops", "containers",
            "deployment", "microservices", "cloud", "kubernetes",
            "software engineer", "backend", "infrastructure",
        ]

    # RESTful Web Services
    if "restful" in n or ("rest" in n and "web service" in n):
        return [
            "rest", "restful", "api", "web services", "http",
            "backend", "microservices", "java", "spring",
            "software engineer", "developer",
        ]

    # Linux Programming
    if "linux programming" in n:
        return [
            "linux", "programming", "systems programming",
            "backend", "infrastructure", "unix", "shell",
            "software engineer", "developer", "networking",
        ]

    # Networking
    if "networking and implementation" in n:
        return [
            "networking", "network", "infrastructure",
            "implementation", "systems", "backend",
            "software engineer", "it", "devops",
        ]

    # Financial Accounting
    if "financial accounting" in n:
        return [
            "financial accounting", "accounting", "finance",
            "financial analysis", "financial statements",
            "bookkeeping", "analyst", "graduate finance",
        ]

    # Basic Statistics
    if "basic statistics" in n:
        return [
            "statistics", "basic statistics", "numerical",
            "data analysis", "quantitative", "analytics",
            "finance", "analyst", "graduate",
        ]

    return []


def normalize_levels(raw_levels: Any) -> list[str]:
    """Normalize job levels using LEVEL_MAP; unknowns are dropped."""

    out: list[str] = []
    for lv in _as_list(raw_levels):
        if lv is None:
            continue
        s = str(lv).strip()
        if not s:
            continue
        norm = LEVEL_MAP.get(s)
        if norm:
            out.append(norm)
    # stable unique
    seen: set[str] = set()
    uniq: list[str] = []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def map_test_type(keys_verbose: Iterable[str]) -> str:
    """Map verbose key labels to comma-joined test_type codes."""

    codes: list[str] = []
    for k in keys_verbose:
        code = TEST_TYPE_MAP.get(k)
        if code and code not in codes:
            codes.append(code)
    return ",".join(codes)


def _get_first(d: dict[str, Any], candidates: list[str]) -> Any:
    for c in candidates:
        if c in d:
            return d[c]
    return None


def coerce_catalog(raw: Any) -> list[dict[str, Any]]:
    """Coerce raw JSON into a list of dict items.

    The raw file shape is not assumed; attempts common shapes.
    """

    if isinstance(raw, list):
        if all(isinstance(x, dict) for x in raw):
            return raw
        raise ValueError("Raw catalog is a list but does not contain dict objects")

    if isinstance(raw, dict):
        # Common wrappers
        for key in ("items", "products", "assessments", "data", "results"):
            v = raw.get(key)
            if isinstance(v, list) and all(isinstance(x, dict) for x in v):
                return v

        # Dict-of-items
        if all(isinstance(v, dict) for v in raw.values()):
            return list(raw.values())

    raise ValueError(
        "Unsupported raw catalog structure; expected list[dict] or dict wrapper"
    )


def build_augmented_text(
    name: str,
    description: str,
    keys_verbose: list[str],
    job_levels: list[str],
    languages: list[str],
    keyword_tags: list[str],
) -> str:
    """Build the single string used for embedding generation."""

    parts = [
        name.strip(),
        (description or "").strip(),
        " ".join(keys_verbose),
        " ".join(job_levels),
        " ".join(languages),
        " ".join(keyword_tags),
    ]
    return " ".join([p for p in parts if p]).strip()


def main() -> None:
    """Entry point for preprocessing."""

    root = Path(__file__).resolve().parent
    raw_path = root / RAW_FILENAME
    out_path = root / OUT_FILENAME

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Missing required input file: {raw_path}. Place {RAW_FILENAME} in the project root."
        )

    raw_json = _read_json(raw_path)
    raw_items = coerce_catalog(raw_json)

    processed: list[dict[str, Any]] = []
    test_type_counts: Counter[str] = Counter()

    null_duration_count = 0
    missing_description_count = 0

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise ValueError(f"Item {idx} is not an object")

        name = _get_first(item, ["name", "title", "assessment_name", "product_name"])
        url = _get_first(item, ["url", "link", "product_url"])
        description = _get_first(item, ["description", "desc", "summary", "overview"]) or ""

        if not name or not isinstance(name, str):
            raise ValueError(f"Item {idx} missing a string name field")
        if not url or not isinstance(url, str):
            raise ValueError(f"Item {idx} ({name}) missing a string url field")

        # keys / pillars
        keys_verbose = _get_first(item, ["keys", "key", "categories", "pillars", "types"])
        keys_verbose_list = [str(x).strip() for x in _as_list(keys_verbose) if str(x).strip()]

        test_type = map_test_type(keys_verbose_list)
        if not test_type:
            # Keep empty if unknown; downstream may still index based on text.
            test_type = ""

        # job levels and languages
        job_levels = normalize_levels(
            _get_first(item, ["job_levels", "jobLevels", "levels", "job level"])  # type: ignore[list-item]
        )
        languages_raw = _get_first(item, ["languages", "language", "lang"])
        languages = [str(x).strip() for x in _as_list(languages_raw) if str(x).strip()]

        # Duration parsing must use duration_raw exclusively; keep duration display separate.
        duration_raw_str = item.get("duration_raw") or item.get("durationRaw")
        duration_display = item.get("duration") or ""
        duration_minutes = parse_duration_minutes(duration_raw_str)

        if duration_minutes is None:
            null_duration_count += 1
        if not str(description).strip():
            missing_description_count += 1

        auto_tags = auto_extract_tags(name, str(description))
        hand_tags = hand_engineered_tags(name)

        # Merge tags with stable uniqueness.
        tags_merged: list[str] = []
        seen: set[str] = set()
        for t in hand_tags + auto_tags:
            t_norm = t.strip().lower()
            if not t_norm:
                continue
            if t_norm not in seen:
                seen.add(t_norm)
                tags_merged.append(t_norm)

        augmented_text = build_augmented_text(
            name=name,
            description=str(description),
            keys_verbose=keys_verbose_list,
            job_levels=job_levels,
            languages=languages,
            keyword_tags=tags_merged,
        )

        processed_item = {
            "name": name.strip(),
            "url": url.strip(),
            "description": str(description).strip(),
            "keys_verbose": keys_verbose_list,
            "test_type": test_type,
            "job_levels": job_levels,
            "languages": languages,
            "duration_display": str(duration_display).strip(),
            "duration_raw": duration_raw_str,
            "duration_minutes": duration_minutes,
            "keyword_tags": tags_merged,
            "augmented_text": augmented_text,
        }

        processed.append(processed_item)
        test_type_counts[test_type or "(empty)"] += 1

    _write_json(out_path, processed)

    print(f"Wrote: {out_path}")
    print(f"Total items processed: {len(processed)}")
    print("Test type distribution:")
    for k, v in sorted(test_type_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {k}: {v}")
    print(f"Items with null duration: {null_duration_count}")
    print(f"Items with missing/empty descriptions: {missing_description_count}")


if __name__ == "__main__":
    main()

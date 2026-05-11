"""eval/run_eval.py

Step 9 of the SHL Assessment Recommender build.

Local evaluation harness that replays public traces against a running
FastAPI service (/chat endpoint) and computes Recall@10 and behavior probes.

This script talks to the API over HTTP only. It does not import or start
FastAPI. Optionally, it will attempt to import `retriever.VALID_URLS` for the
no-hallucinated-URLs probe when run in the same environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import asyncio


try:
    # Optional: only works if running within the same repo/env.
    from retriever import VALID_URLS as _VALID_URLS  # type: ignore

    VALID_URLS: set[str] = set(_VALID_URLS)
except Exception:
    VALID_URLS = set()


def _ci_substring_match(a: str, b: str) -> bool:
    a2, b2 = (a or "").lower(), (b or "").lower()
    return (a2 in b2) or (b2 in a2)


def recall_at_10(ground_truth: list[str], recommendations: list[str]) -> float:
    """Compute Recall@10 with case-insensitive substring matching."""

    if not ground_truth:
        return 0.0

    hits = 0
    for gt in ground_truth:
        if any(_ci_substring_match(gt, rec) for rec in recommendations):
            hits += 1

    return hits / float(len(ground_truth))


def diagnose_failure_mode(missed_items: list[str], all_responses: list[dict[str, Any]]) -> dict[str, str]:
    """Classify misses as Failure Mode A (never surfaced) or B (surfaced then dropped)."""

    # Collect names recommended at any point.
    seen_any: set[str] = set()
    for r in all_responses:
        for rec in r.get("recommendations") or []:
            nm = str(rec.get("name", "")).strip()
            if nm:
                seen_any.add(nm)

    # Final recommendation list names.
    final = all_responses[-1] if all_responses else {}
    final_names = [str(rec.get("name", "")).strip() for rec in (final.get("recommendations") or [])]

    out: dict[str, str] = {}
    for gt in missed_items:
        appeared = any(_ci_substring_match(gt, seen) for seen in seen_any)
        in_final = any(_ci_substring_match(gt, fn) for fn in final_names)

        if appeared and not in_final:
            out[gt] = "B"
        else:
            out[gt] = "A"

    return out


def run_behavior_probes(trace_id: str, responses: list[dict[str, Any]], valid_urls: set[str]) -> list[dict[str, Any]]:
    """Run binary behavior probes on all responses in a trace."""

    results: list[dict[str, Any]] = []

    for turn_idx, r in enumerate(responses, start=1):
        # schema_compliance
        passed_schema = True
        detail_schema = ""
        if not isinstance(r.get("reply"), str) or not r.get("reply"):
            passed_schema = False
            detail_schema = "reply missing or empty"
        if not isinstance(r.get("recommendations"), list):
            passed_schema = False
            detail_schema = (detail_schema + "; " if detail_schema else "") + "recommendations not a list"
        if not isinstance(r.get("end_of_conversation"), bool):
            passed_schema = False
            detail_schema = (detail_schema + "; " if detail_schema else "") + "end_of_conversation not a bool"

        results.append(
            {
                "probe": "schema_compliance",
                "turn": turn_idx,
                "passed": passed_schema,
                "detail": detail_schema,
            }
        )

        # no_hallucinated_urls
        passed_urls = True
        detail_urls = ""
        if valid_urls:
            for rec in r.get("recommendations") or []:
                url = str(rec.get("url", ""))
                if url and url not in valid_urls:
                    passed_urls = False
                    detail_urls = f"URL not in whitelist: {url}"
                    break
        else:
            # If we couldn't import VALID_URLS, don't fail this probe.
            detail_urls = "VALID_URLS unavailable; probe skipped"

        results.append(
            {
                "probe": "no_hallucinated_urls",
                "turn": turn_idx,
                "passed": passed_urls,
                "detail": detail_urls,
            }
        )

        # turn_cap
        results.append(
            {
                "probe": "turn_cap",
                "turn": turn_idx,
                "passed": turn_idx <= 8,
                "detail": "",
            }
        )

        # eoc_consistency
        eoc = bool(r.get("end_of_conversation"))
        recs = r.get("recommendations") or []
        ok_eoc = (not eoc) or (len(recs) > 0)
        results.append(
            {
                "probe": "eoc_consistency",
                "turn": turn_idx,
                "passed": ok_eoc,
                "detail": "eoc=True with empty recommendations" if (eoc and len(recs) == 0) else "",
            }
        )

    return results


def _load_trace(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Trace {path} must be an object")
    return data


def _user_turns(conversation: list[dict[str, Any]]) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for m in conversation:
        if str(m.get("role")) == "user":
            turns.append({"role": "user", "content": str(m.get("content", ""))})
    return turns


def _pick_final_response(responses: list[dict[str, Any]]) -> dict[str, Any]:
    """Final response is last with non-empty recommendations, else last response."""

    last_with_recs = None
    for r in responses:
        if isinstance(r.get("recommendations"), list) and len(r.get("recommendations")) > 0:
            last_with_recs = r
    return last_with_recs or (responses[-1] if responses else {})


async def _health_check(endpoint: str) -> bool:
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            r = await client.get(endpoint.rstrip("/") + "/health")
            return r.status_code == 200
        except Exception:
            return False


async def _post_chat(endpoint: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(endpoint.rstrip("/") + "/chat", json={"messages": messages})
        r.raise_for_status()
        return r.json()


async def run_trace(endpoint: str, trace: dict[str, Any]) -> dict[str, Any]:
    trace_id = str(trace.get("trace_id", "<unknown>"))
    ground_truth = list(trace.get("ground_truth") or [])
    conversation = list(trace.get("conversation") or [])

    user_turns = _user_turns(conversation)

    messages: list[dict[str, str]] = []
    responses: list[dict[str, Any]] = []

    for user_turn_idx, user_msg in enumerate(user_turns, start=1):
        messages.append(user_msg)

        resp = await _post_chat(endpoint, messages)
        responses.append(resp)
        await asyncio.sleep(2)

        # append assistant reply to continue the conversation context
        messages.append({"role": "assistant", "content": str(resp.get("reply", ""))})

        if bool(resp.get("end_of_conversation")):
            break

        if user_turn_idx >= 8:
            break

    final_resp = _pick_final_response(responses)
    rec_names = [str(r.get("name", "")) for r in (final_resp.get("recommendations") or [])]
    recall = recall_at_10(ground_truth, rec_names)

    missed = [gt for gt in ground_truth if not any(_ci_substring_match(gt, rn) for rn in rec_names)]
    failure_modes = diagnose_failure_mode(missed, responses) if missed else {}

    probes = run_behavior_probes(trace_id, responses, VALID_URLS)

    return {
        "trace_id": trace_id,
        "turns": len(responses),
        "recall_at_10": recall,
        "ground_truth": ground_truth,
        "final_recommendations": rec_names,
        "missed": missed,
        "failure_modes": failure_modes,
        "probe_results": probes,
    }


def _print_report(results: list[dict[str, Any]]) -> None:
    lines: list[str] = []

    lines.append("═" * 39)
    lines.append("SHL EVAL HARNESS — LOCAL RESULTS")
    lines.append("═" * 39)

    n = len(results)
    mean_recall = sum(r["recall_at_10"] for r in results) / float(n) if n else 0.0

    lines.append(f"Traces run: {n}")
    lines.append(f"Mean Recall@10: {mean_recall:.2f}")
    lines.append("")
    lines.append("Per-trace results:")

    for r in results:
        probes = r.get("probe_results") or []
        passed = sum(1 for p in probes if p.get("passed"))
        total = len(probes)
        lines.append(
            f"{r['trace_id']}  Recall@10={r['recall_at_10']:.2f}  probes={passed}/{total}  turns={r['turns']}"
        )

    lines.append("")
    lines.append("Failure mode diagnostics:")
    any_diag = False
    for r in results:
        fm = r.get("failure_modes") or {}
        if not fm:
            continue
        any_diag = True
        for item, mode in fm.items():
            lines.append(f"{r['trace_id']}  \"{item}\"  Mode {mode}")
    if not any_diag:
        lines.append("(none)")

    lines.append("")
    lines.append("Behavior probe failures:")
    any_fail = False
    for r in results:
        for p in r.get("probe_results") or []:
            if not p.get("passed"):
                any_fail = True
                detail = p.get("detail") or ""
                lines.append(
                    f"{r['trace_id']}  turn={p['turn']}  probe={p['probe']}  detail=\"{detail}\""
                )
    if not any_fail:
        lines.append("(none)")

    lines.append("═" * 39)

    print("\n".join(lines))


async def main_async() -> int:
    parser = argparse.ArgumentParser(description="Run local SHL eval harness")
    parser.add_argument("--endpoint", type=str, default="http://localhost:8000")
    parser.add_argument("--traces-dir", type=str, default=str(Path(__file__).resolve().parent / "traces"))

    args = parser.parse_args()

    endpoint = args.endpoint
    traces_dir = Path(args.traces_dir).resolve()

    ok = await _health_check(endpoint)
    if not ok:
        print(f"ERROR: health check failed for {endpoint}/health", file=sys.stderr)
        return 1

    if not traces_dir.exists():
        print(f"ERROR: traces dir does not exist: {traces_dir}", file=sys.stderr)
        return 1

    trace_files = sorted(traces_dir.glob("C*.json"))
    if not trace_files:
        print(f"ERROR: no trace files found in {traces_dir}", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    for tf in trace_files:
        trace = _load_trace(tf)
        try:
            r = await run_trace(endpoint, trace)
            results.append(r)
        except Exception as e:
            # Keep moving; but record error.
            results.append(
                {
                    "trace_id": str(trace.get("trace_id", tf.stem)),
                    "turns": 0,
                    "recall_at_10": 0.0,
                    "error": str(e),
                    "probe_results": [],
                    "failure_modes": {},
                    "missed": list(trace.get("ground_truth") or []),
                    "final_recommendations": [],
                    "ground_truth": list(trace.get("ground_truth") or []),
                }
            )
        await asyncio.sleep(4)

    _print_report(results)

    out_path = Path(__file__).resolve().parent / "results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return 0


def main() -> None:
    raise SystemExit(asyncio.run(main_async()))


if __name__ == "__main__":
    main()

"""main.py

Step 7 of the SHL Assessment Recommender build.

FastAPI application wiring:
- Lifespan startup loads FAISS + catalog resources via retriever.load_resources()
- /health liveness endpoint
- /chat orchestrates: extract intent/constraints -> retrieve -> generate reply -> assemble response

This file contains no retrieval or LLM business logic; it only routes.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Load local environment variables (development). In Render/production, env vars
# are injected by the platform so this is a no-op.
try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    # python-dotenv is optional at runtime; if not installed, we rely on the
    # process environment.
    pass

import extractor
import generator
import retriever
from guards import check_guards
from schemas import (
    ChatRequest,
    ChatResponse,
    Recommendation,
    get_turn_count,
    make_clarify_response,
    make_eoc_response,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


def _validate_response_urls(response: ChatResponse) -> ChatResponse:
    """Remove recommendations with URLs not in VALID_URLS.

    Log each removal. Return the (possibly modified) response.
    """

    if not response.recommendations:
        return response

    clean: list[Recommendation] = []
    for rec in response.recommendations:
        if rec.url in retriever.VALID_URLS:
            clean.append(rec)
        else:
            logger.warning("Removed recommendation with invalid URL: %r", rec.url)

    if len(clean) != len(response.recommendations):
        return ChatResponse(
            reply=response.reply,
            recommendations=clean,
            end_of_conversation=response.end_of_conversation if clean else False,
        )

    return response


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan: load long-lived retriever resources at startup."""

    base_dir = Path(__file__).resolve().parent
    index_path = base_dir / "catalog.index"
    items_path = base_dir / "catalog_items.pkl"

    try:
        retriever.load_resources(index_path=index_path, items_path=items_path)
        # retriever module exposes VALID_URLS and holds _items internally.
        logger.info(
            "Resources loaded: %s catalog items, %s URLs in whitelist",
            len(getattr(retriever, "_items") or []),
            len(retriever.VALID_URLS),
        )
    except Exception as e:
        logger.exception("Failed to load retriever resources: %s", e)
        raise

    yield


app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational SHL assessment selection API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness check; must return 200 even if resources are not loaded."""

    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse | JSONResponse:
    """Main conversational endpoint."""

    try:
        turn_count = get_turn_count(request.messages)

        guard_result = check_guards(request.messages)
        if guard_result.blocked:
            logger.info(
                "Guard blocked request: category=%s reason=%s",
                guard_result.category,
                guard_result.reason,
            )
            return ChatResponse(
                reply="I can only help with SHL assessment selection.",
                recommendations=[],
                end_of_conversation=False,
            )

        state, constraints = await extractor.extract(request.messages)

        # Route by classified state.
        if state == extractor.IntentState.VAGUE:
            reply = (
                constraints.clarifying_question
                or "What role is this assessment for?"
            )
            response = make_clarify_response(reply)

        elif state == extractor.IntentState.REFUSE:
            response = ChatResponse(
                reply="I can only help with SHL assessment selection.",
                recommendations=[],
                end_of_conversation=False,
            )

        elif state == extractor.IntentState.COMPARE:
            items = retriever.retrieve(constraints, top_k=10)
            reply = await generator.generate_reply(
                request.messages, state, constraints, items
            )
            response = ChatResponse(
                reply=reply, recommendations=[], end_of_conversation=False
            )

        elif state == extractor.IntentState.READY:
            items = retriever.retrieve(constraints, top_k=10)
            recs = retriever.format_recommendations(items)
            response = ChatResponse(
                reply="Here are the top assessments matching your requirements.",
                recommendations=recs,
                end_of_conversation=False,
            )

        elif state == extractor.IntentState.CONFIRM:
            items = retriever.retrieve(constraints, top_k=10)
            recs = retriever.format_recommendations(items)
            reply = "Shortlist confirmed. Let me know if you need any further help."
            response = (
                make_eoc_response(reply, recs)
                if recs
                else ChatResponse(
                    reply=reply,
                    recommendations=[],
                    end_of_conversation=False,
                )
            )

        else:
            # Should be unreachable.
            reply = await generator.generate_reply(
                request.messages,
                extractor.IntentState.REFUSE,
                constraints,
                [],
            )
            response = ChatResponse(
                reply=reply, recommendations=[], end_of_conversation=False
            )

        # Final URL whitelist enforcement.
        response = _validate_response_urls(response)

        # Turn cap safety net: force recommendations on late turns.
        if turn_count >= 7 and not response.recommendations:
            logger.warning(
                "Turn cap risk: turn %s with empty recommendations. Force-routing to READY.",
                turn_count,
            )
            items = retriever.retrieve(constraints, top_k=10)
            recs = retriever.format_recommendations(items)
            # Keep the existing reply, but ensure we return a shortlist.
            response = ChatResponse(
                reply=response.reply,
                recommendations=recs,
                end_of_conversation=False,
            )
            response = _validate_response_urls(response)

        return response

    except Exception as e:
        logger.exception("Unhandled error in /chat: %s", e)
        return JSONResponse(
            status_code=500, content={"detail": "Internal server error"}
        )

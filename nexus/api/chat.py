"""
NEXUS demo chat endpoint.

One request runs the full pipeline the project already has, with the guards
wrapped around it:

    input guard -> query plan -> ReAct agent -> retrieval for citations
                -> output guard -> answer + sources + scores

Nothing here re-implements retrieval or reasoning; it calls the existing
modules and adds the two guards.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from loguru import logger

from guardrails.input_guard import check_input
from guardrails.output_guard import check_output

router = APIRouter(tags=["demo"])


class AskRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=20)
    use_agent: bool = False


class SourceOut(BaseModel):
    chunk_id: Optional[str] = None
    doc_id: Optional[str] = None
    company: Optional[str] = None
    year: Optional[int] = None
    page_number: Optional[int] = None
    score: Optional[float] = None
    text: str = ""


class AskResponse(BaseModel):
    answer: str
    query_type: Optional[str] = None
    sources: List[SourceOut] = []
    guardrails: Dict[str, Any] = {}
    trajectory: Dict[str, Any] = {}
    blocked: bool = False
    latency_ms: int = 0


_FIGURE_WORDS = ("revenue", "net income", "earnings", "profit", "eps", "income", "expense", "margin")


def _expand_query(query: str) -> str:
    """Figure questions live on the statement pages; add the words those pages use."""
    low = query.lower()
    if any(w in low for w in _FIGURE_WORDS):
        return query + " consolidated statements of income total net revenue net income table"
    return query


def _prune_unavailable_tools() -> None:
    """The demo database has no metrics table rows and no graph store: do not offer those tools."""
    from agent.tools import TOOL_REGISTRY

    for name in ("sql_query", "graph_search"):
        TOOL_REGISTRY.pop(name, None)


_prune_unavailable_tools()


async def _highlight_chunks(query: str):
    """For figure questions, pull the company's financial-highlights pages first.

    Plain vector search misses these table pages, so match them by company, year and heading.
    """
    import re
    from types import SimpleNamespace

    low = query.lower()
    if not any(w in low for w in _FIGURE_WORDS):
        return []
    from db.neon import fetch

    docs = await fetch("SELECT doc_id::text AS doc_id, company, year FROM documents")
    years = re.findall(r"\b(20\d\d)\b", query)
    picked = []
    for d in docs:
        names = [w for w in re.findall(r"[a-z]{4,}", (d["company"] or "").lower())]
        if names and any(n in low for n in names) and (not years or str(d["year"]) in years):
            picked.append(d["doc_id"])
    if not picked:
        return []
    rows = await fetch(
        """
        SELECT chunk_id::text AS chunk_id, text FROM chunks
        WHERE doc_id::text = ANY($1::text[])
          AND (text ILIKE '%financial highlights%' OR text ILIKE '%summary of consolidated financial highlights%'
               OR text ILIKE '%consolidated statements of income%')
          AND text ILIKE '%net income%'
        ORDER BY page_number LIMIT 3
        """,
        picked,
    )
    return [SimpleNamespace(chunk_id=r["chunk_id"], text=r["text"], score=1.0) for r in rows]


async def _fetch_sources(query: str, top_k: int) -> List[Dict[str, Any]]:
    """Retrieve the passages that will be shown as citations."""
    boosted = await _highlight_chunks(query)
    query = _expand_query(query)
    from db.neon import fetch
    from ingestion.embedder import embed_single
    from retrieval.hybrid import hybrid_retrieve

    embedding = await asyncio.to_thread(embed_single, query)
    chunks = await hybrid_retrieve(query, embedding, top_k=top_k)
    seen = {str(c.chunk_id) for c in boosted}
    chunks = list(boosted) + [c for c in chunks if str(c.chunk_id) not in seen]
    chunks = chunks[: max(top_k, len(boosted))]
    if not chunks:
        return []

    ids = [str(c.chunk_id) for c in chunks]
    rows = await fetch(
        """
        SELECT c.chunk_id::text AS chunk_id, c.doc_id::text AS doc_id, c.page_number,
               d.company, d.year
        FROM chunks c LEFT JOIN documents d ON d.doc_id = c.doc_id
        WHERE c.chunk_id::text = ANY($1::text[])
        """,
        ids,
    )
    meta = {r["chunk_id"]: dict(r) for r in rows}

    out: List[Dict[str, Any]] = []
    for chunk in chunks:
        info = meta.get(str(chunk.chunk_id), {})
        out.append(
            {
                "chunk_id": str(chunk.chunk_id),
                "doc_id": info.get("doc_id"),
                "company": info.get("company"),
                "year": info.get("year"),
                "page_number": info.get("page_number"),
                "score": float(getattr(chunk, "score", 0.0) or 0.0),
                "text": (getattr(chunk, "text", "") or "")[:4000],
            }
        )
    return out



SYNTH_SYSTEM = (
    "You answer questions about financial filings. Use ONLY the numbered excerpts given. "
    "Cite the page for every claim, like (Berkshire Hathaway 2024, p. 10). "
    "Quote figures exactly as they appear. If the excerpts do not contain the answer, say so plainly "
    "in one sentence and do not guess."
)


async def _synthesize(query: str, sources: List[Dict[str, Any]]) -> str:
    """One grounded generation over the retrieved excerpts (no agent loop)."""
    import httpx

    from config import settings

    if not sources:
        return "I could not find anything in the indexed filings that answers that question."
    blocks = []
    for i, s in enumerate(sources[:6], 1):
        blocks.append(
            f"[{i}] {s.get('company')} {s.get('year')}, page {s.get('page_number')}:\n{(s.get('text') or '')[:1400]}"
        )
    prompt = f"Excerpts:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {query}\n\nAnswer:"
    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            f"{settings.openrouter_base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.llm_model_synthesis,
                "messages": [
                    {"role": "system", "content": SYNTH_SYSTEM},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 700,
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


async def ask(query: str, use_agent: bool = False, top_k: int = 8) -> Dict[str, Any]:
    """Run one question through guards, planning, the agent and retrieval."""
    started = time.perf_counter()

    guard_in = check_input(query)
    if guard_in.blocked:
        return {
            "answer": (
                "That request looks like an attempt to redirect the assistant rather than "
                "a question about the documents, so it was not run."
            ),
            "blocked": True,
            "sources": [],
            "guardrails": {"input": guard_in.to_dict()},
            "trajectory": {},
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }

    safe_query = guard_in.sanitized

    from agent.query_plan import QueryPlanClassifier
    from agent.react_loop import ReActAgent

    plan = await QueryPlanClassifier().classify(safe_query)

    answer = ""
    trace_dicts: List[Dict[str, Any]] = []
    tools_used: List[str] = []

    if use_agent:
        agent = ReActAgent()
        response = await agent.run(safe_query, plan)
        answer = response.final_answer
        tools_used = response.tools_used
        trace_dicts = [
            {
                "thought": step.thought,
                "action": step.action,
                "action_input": step.action_input,
                "observation": (step.observation or "")[:600],
            }
            for step in response.trace
        ]
    else:
        sources = await _fetch_sources(safe_query, top_k)
        try:
            answer = await _synthesize(safe_query, sources)
        except Exception as exc:  # keep the demo answering even if the model call fails
            answer = "\n\n".join(s["text"] for s in sources[:3])
            tools_used = [f"synthesis_failed: {type(exc).__name__}"]

    sources = await _fetch_sources(safe_query, top_k)
    contexts = [s["text"] for s in sources]
    guard_out = check_output(answer, contexts, sources)

    from evaluation.trajectory_scorer import score_trajectory

    trajectory = score_trajectory(
        [
            {"action": t["action"], "observation": t["observation"]}
            for t in trace_dicts
        ],
        plan.query_type,
    ).to_dict()

    return {
        "answer": guard_out.sanitized_answer,
        "query_type": plan.query_type,
        "sources": sources,
        "guardrails": {"input": guard_in.to_dict(), "output": guard_out.to_dict()},
        "trajectory": {**trajectory, "tools_used": tools_used or trajectory["tools_used"]},
        "blocked": False,
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }


@router.post("/ask", response_model=AskResponse)
async def ask_endpoint(request: AskRequest):
    try:
        result = await ask(request.query, use_agent=request.use_agent, top_k=request.top_k)
        return AskResponse(**result)
    except Exception as exc:  # pragma: no cover - surfaced to the demo user
        logger.exception("ask failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
